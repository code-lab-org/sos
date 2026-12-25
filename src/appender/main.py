import json
import logging
import os
import signal
import sys
from datetime import timedelta,datetime
import geopandas as gpd
import numpy as np
import pandas as pd
from boto3.s3.transfer import TransferConfig
from constellation_config_files.schemas import VectorLayer
from nost_tools.application_utils import ShutDownObserver
from nost_tools.configuration import ConnectionConfig
from nost_tools.managed_application import ManagedApplication
from nost_tools.observer import Observer
from nost_tools.simulator import Mode, Simulator
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.sos_tools.aws_utils import AWSUtils
from src.sos_tools.data_utils import DataUtils

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger()

class Environment(Observer):
    """
    *The Environment object class inherits properties from the Observer object class in the NOS-T tools library*

    Attributes:
        app (:obj:`ManagedApplication`): An application containing a test-run namespace, a name and description for the app, client credentials, and simulation timing instructions
        grounds (:obj:`DataFrame`): DataFrame of ground station information including groundId (*int*), latitude-longitude location (:obj:`GeographicPosition`), min_elevation (*float*) angle constraints, and operational status (*bool*)
    """

    def __init__(self, app, set_expiration = False, expiration_time=None, enable_uploads=None):
        self.app = app
        self.counter = 0
        # master_gdf_all is now the single request ledger; master_components is no longer used
        # self.master_components = []
        self.master_gdf_all = gpd.GeoDataFrame()
        self.master_gdf = gpd.GeoDataFrame()
        self.master_output_copy = gpd.GeoDataFrame()
        self.visualize_selected = False  # True
        self.set_expiration = set_expiration
        self.expiration_time = expiration_time
        self.count_valid_requests = 0
        self.count_expired_requests = 0        

        # Flag to control S3 uploads - check environment variable if not explicitly set
        if enable_uploads is None:
            self.enable_uploads = os.environ.get("ENABLE_UPLOADS", "true").lower() in (
                "true",
                "1",
                "yes",
            )
        else:
            self.enable_uploads = enable_uploads

        self.current_simulation_date = None
        self.output_directory = os.path.join("outputs", self.app.app_name)
        self.data_utils = DataUtils()
        self.data_utils.create_directories([self.output_directory])

    def add_prefix_to_columns(self, gdf, prefix):
        """
        Adds a prefix to each column name in the GeoDataFrame, except for the 'geometry' column.

        Inputs:
            gdf (GeoDataFrame): The GeoDataFrame whose columns will be prefixed.
            prefix (str): The prefix to add to each column name.

        Returns:
            GeoDataFrame: The GeoDataFrame with each column name prefixed
        """
        gdf.columns = [
            prefix + col if col != "geometry" else col for col in gdf.columns
        ]
        return gdf    

    def add_columns(self, gdf):
        """
        Adds columns to the GeoDataFrame that will be filled by the simulator.

        Inputs:
            gdf (GeoDataFrame): The GeoDataFrame to which the columns will be added.

        Returns:
            GeoDataFrame: The GeoDataFrame with the additional columns added.
        """
        # gdf["simulator_simulation_status"] = pd.Series(dtype="string")
        # Initialization with "pending" was made to enable easier filtering(NaN values caused issues in filtering)
        gdf["simulator_simulation_status"] = "pending"
        gdf["simulator_completion_date"] = pd.NaT
        gdf["simulator_completion_date"] = pd.to_datetime(gdf["simulator_completion_date"], utc=True)  # adding this code to avoid warning when updating daily completion date from simulator(time zone naive/aware issue)        
        
        if self.set_expiration:            
            gdf["simulator_expiration_date"] = pd.to_datetime(
                gdf["planner_time"], utc=True
            ) + timedelta(days=int(self.expiration_time))
            logger.info("Expiration time set to %s days", self.expiration_time)
        else:            
            logger.info("Expiration time not set setting expiration date as infinite (future date)")
            gdf["simulator_expiration_date"] = pd.Timestamp.max.tz_localize("UTC")

        # gdf["simulator_expiration_status"] = pd.Series(dtype="string")
        # Initializing all rows as "active" to avoid issues with NaN values during filtering
        gdf["simulator_expiration_status"] = "active"
        gdf["simulator_satellite"] = pd.Series(dtype="string")
        # gdf["simulator_polygon_groundtrack"] = np.nan  # None
        gdf["simulator_polygon_groundtrack"] = gpd.GeoSeries([None] * len(gdf))
        gdf["planner_latitude"] = gdf["planner_centroid"].y
        gdf["planner_longitude"] = gdf["planner_centroid"].x
        gdf["planner_centroid"] = gdf["planner_centroid"].to_wkt()      
        
        return gdf
    
    def update_expiration(self, gdf):
        """
        Updates the expiration status column based on the current simulation time.

        Inputs:
            gdf (GeoDataFrame): The GeoDataFrame whose expiration status will be updated.

        Returns:
            GeoDataFrame: The GeoDataFrame with the updated expiration status.
        """
        current_sim_time = self.app.simulator.get_time()
        if isinstance(current_sim_time, (int, float)):
            current_sim_time = datetime.fromtimestamp(current_sim_time)

        # Build mask: only update rows that are NOT completed and NOT expired
        # mask = (
        #     (gdf["simulator_simulation_status"] != "Completed") &
        #     (gdf["simulator_expiration_status"] != "expired")
        # )
        # Only active rows can expire, so superseded rows are never overwritten as expired
        mask = (
            (gdf["simulator_simulation_status"] != "Completed") &
            (gdf["simulator_expiration_status"] == "active")
        )

        # Count of rows in mask before update
        masked_rows_count = mask.sum()


        # Determine which requests will expire
        expire_mask = (
            mask &
            (gdf["simulator_expiration_date"].dt.date < current_sim_time.date())
        )

        # Count expired requests
        expired_requests_count = expire_mask.sum()
        self.count_expired_requests = expired_requests_count


        # Only mark expired; leave everything else as "active"
        gdf.loc[
            mask & (gdf["simulator_expiration_date"].dt.date < current_sim_time.date()),
            "simulator_expiration_status"
        ] = "expired"

        logger.info(
            "Expiration status counts after update: %s",
            gdf["simulator_expiration_status"].value_counts(dropna=False).to_dict(),
        )

        return gdf

    # New method: closes active requests at locations the planner has requested again
    def mark_superseded(self, gdf, new_component):
        """
        Marks active requests as superseded when the planner issues a new request
        for the same location.

        Inputs:
            gdf (GeoDataFrame): The request ledger (master_gdf_all) before the new batch is added.
            new_component (GeoDataFrame): The new batch of requests from the planner.

        Returns:
            GeoDataFrame: The ledger with superseded requests marked.
        """
        # Locations requested in the new planner batch
        new_locations = set(new_component.geometry.to_wkt())
        # Only active, not completed requests at those locations are superseded
        mask = (
            (gdf["simulator_simulation_status"] != "Completed")
            & (gdf["simulator_expiration_status"] == "active")
            & (gdf.geometry.to_wkt().isin(new_locations))
        )
        gdf.loc[mask, "simulator_expiration_status"] = "superseded"
        logger.info("Superseded requests: %d", mask.sum())
        return gdf

    def reorder_columns(self, gdf):
        """
        Reorders the columns of the GeoDataFrame to a specific order.

        Inputs:
            gdf (GeoDataFrame): The GeoDataFrame whose columns will be reordered.

        Returns:
            GeoDataFrame: The GeoDataFrame with the columns reordered.
        """
        gdf = gdf[
            [
                "simulator_id",
                "planner_time",
                "planner_final_eta",
                "planner_latitude",
                "planner_longitude",
                "simulator_expiration_date",
                "simulator_expiration_status",
                "simulator_simulation_status",
                "simulator_completion_date",
                "simulator_satellite",
                "simulator_polygon_groundtrack",
                "geometry",
            ]
        ]
        return gdf

    def process_component(self, component_gdf):
        """
        Inputs:
            component_gdf (GeoDataFrame): The GeoDataFrame of the component to process.
            counter (int): The counter to use for assigning unique IDs to the component.

        Returns:
            GeoDataFrame: The processed GeoDataFrame of the component.
        """
        logger.info("Processing component GeoJSON.")
        # Reproject to a CRS suitable for Missouri River Basin (Conus Albers)
        component_gdf_proj = component_gdf.to_crs(epsg=5070)
        # Compute centroid accurately in projected coordinates
        component_gdf["centroid"] = component_gdf_proj.centroid.to_crs(epsg=4326)
        # component_gdf["centroid"] = component_gdf.centroid
        component_gdf = self.add_prefix_to_columns(component_gdf, "planner_")
        component_gdf = self.add_columns(component_gdf)
        component_gdf["simulator_id"] = range(
            self.counter, self.counter + len(component_gdf)
        )
        component_gdf = self.reorder_columns(component_gdf)
        component_gdf = component_gdf.to_crs(epsg=4326)

        logger.info("Processing component GeoJSON successfully completed.")
        return component_gdf

    def remove_duplicates(self,master_gdf):
        """
        Removes duplicate rows from the master GeoDataFrame.

        Returns:
            GeoDataFrame: The master GeoDataFrame with duplicates
        """
        completed_rows = master_gdf[
            master_gdf["simulator_simulation_status"] == "Completed"
        ]
        none_rows = master_gdf[
            master_gdf["simulator_simulation_status"].isna()
            | (master_gdf["simulator_simulation_status"] == "pending")
        ]
        most_recent_none_rows = none_rows.loc[
            none_rows.groupby("geometry")["planner_time"].idxmax()
        ]
        master_gdf = pd.concat(
            [completed_rows, most_recent_none_rows], ignore_index=True
        )

       # --- LOGGING WITHOUT NEW VARIABLES ---

        logger.info(f"Original rows: {len(completed_rows) + len(none_rows)}")
        logger.info(f"Rows after duplicate removal: {len(master_gdf)}")
        logger.info(f"Rows removed: {(len(completed_rows) + len(none_rows)) - len(master_gdf)}")

        return master_gdf

    def message_to_geojson(self, body):
        """
        Converts a message body to a GeoDataFrame.

        Inputs:
            body (bytes): The message body to convert.

        Returns:
            GeoDataFrame: The GeoDataFrame created from the message
        """
        logger.info("Converting message body to GeoDataFrame.")
        body = body.decode("utf-8")
        logger.info("Decoding body completed")
        data = VectorLayer.model_validate_json(body)
        logger.info("Validating body completed")
        features = json.loads(data.vector_layer)["features"]

        # --- FIX: handle zero-feature GeoJSON safely ---
        if not features:
            logger.warning("Received GeoJSON with zero features. Returning empty GeoDataFrame with geometry column.")
            return gpd.GeoDataFrame(
                {"geometry": gpd.GeoSeries([], dtype="geometry")},
                geometry="geometry",
                crs="EPSG:4326"
            )

        # Normal path
        k = gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")
        logger.info("Conversion to GeoDataFrame completed")

        return k

    def on_planner(self, ch, method, properties, body):
        """
        Responds to messages from planner application

        Inputs:
            ch (Channel): The channel on which the message was received.
            method (Method): The method used to receive the message.
            properties (Properties): The properties of the message.
            body (bytes): The body of the message.

        """
        logger.info("entering appender _on_planner")
        # Establish connection to S3
        s3 = AWSUtils().client

        # date = self.app.simulator.get_time()
        # date_new_format = str(date.date()).replace("-", "")
        

        # Convert the message body to a GeoDataFrame
        component_gdf = self.message_to_geojson(body)

        # Process the component GeoDataFrame
        component_gdf = self.process_component(component_gdf)
        # self.master_components.append(component_gdf)
        # self.counter += len(component_gdf)
        # self.master_gdf_all = pd.concat(self.master_components, ignore_index=True)
        # self.master_gdf_all = self.update_expiration(self.master_gdf_all)
        # Append the new batch directly to the ledger so statuses set earlier are kept
        self.counter += len(component_gdf)
        if self.master_gdf_all.empty:
            # First planner batch: nothing to expire or supersede yet
            self.master_gdf_all = component_gdf.copy()
        else:
            # Order matters: expire first, then supersede, then append the new batch
            self.master_gdf_all = self.update_expiration(self.master_gdf_all)
            self.master_gdf_all = self.mark_superseded(self.master_gdf_all, component_gdf)
            self.master_gdf_all = pd.concat([self.master_gdf_all, component_gdf], ignore_index=True)
        # self.master_gdf = self.remove_duplicates(self.master_gdf_all)
        # Statuses now decide what is open, so master_gdf is a copy of the full ledger;
        # the send filter below drops superseded, expired and completed rows
        self.master_gdf = self.master_gdf_all.copy()
        self.master_gdf = self.master_gdf.sort_values(by="simulator_id").reset_index(drop=True)       
        self.master_output_copy = self.master_gdf_all.copy()
        date = self.app.simulator.get_time()
        logger.info(
            "Simulator time: value=%r, type=%s",
            date,
            type(date).__name__,
        )

        date_new_format = str(date.date()).replace("-", "")
        self.current_simulation_date = os.path.join(
            self.output_directory, str(date.date())
        )
        self.data_utils.create_directories([self.current_simulation_date])
        output_file = os.path.join(
            self.current_simulation_date, f"appender_master_{date_new_format}.geojson"
        )

        # Logging the column names and data types before saving to GeoJSON
        logger.info("Master GeoDataFrame columns and data types before saving to GeoJSON: %s", self.master_gdf.dtypes.to_dict())

        # Converting polygon groundtrack to WKT format before saving to GeoJSON to avoid issues with complex geometries in GeoJSON
        self.master_gdf["simulator_polygon_groundtrack"] = self.master_gdf["simulator_polygon_groundtrack"].to_wkt()
        
        self.master_gdf.to_file(
            output_file,
            driver="GeoJSON",
        )

        # Upload to S3 only if uploads are enabled
        if self.enable_uploads:
            logger.info("Uploading file to S3: %s", output_file)
            s3.upload_file(
                Bucket="snow-observing-systems",
                Key=output_file,
                Filename=output_file,
                Config=TransferConfig(use_threads=False),
            )
        else:
            logger.info("Upload skipped (uploads disabled): %s", output_file)

        # logger.info(f"Expiration status column data in master_gdf:{self.master_gdf['simulator_expiration_status'].value_counts(dropna=False).to_dict()}")
 
        # if self.set_expiration:
        #     filtered_gdf = self.master_gdf[
        #         self.master_gdf["simulator_expiration_status"] != "expired"
        #     ].copy()
        # else:
        #     filtered_gdf = self.master_gdf.copy()
        # Superseded requests are never sent; expired ones are dropped only when expiration is enabled
        filtered_gdf = self.master_gdf[
            self.master_gdf["simulator_expiration_status"] != "superseded"
        ].copy()
        if self.set_expiration:
            filtered_gdf = filtered_gdf[
                filtered_gdf["simulator_expiration_status"] != "expired"
            ]

        logger.info("Master gdf data length: %d", len(self.master_gdf))
        logger.info("Filtered gdf based on expiration: %d", len(filtered_gdf))

        filtered_gdf["simulator_completion_date"] = filtered_gdf["simulator_completion_date"].astype(str)
        filtered_gdf["simulator_expiration_date"] = filtered_gdf["simulator_expiration_date"].astype(str)

        # Filter rows that are Completed 
        filtered_gdf = filtered_gdf[
            filtered_gdf["simulator_simulation_status"] != "Completed"
        ]

        logger.info("Filtered gdf after removing Completed simulations: %d", len(filtered_gdf))

        # Count of row in filtered gdf
        self.count_valid_requests = len(filtered_gdf)
        # Writing the metrics to the metrics file
        self.generate_metric_file(date_new_format)
        
        selected_json_data = filtered_gdf.to_json()
        self.app.send_message(
            self.app.app_name,
            "master",  # ["master", "selected"],
            VectorLayer(vector_layer=selected_json_data).model_dump_json(),
        )

        logger.info("Sent message to simulator. Length of data sent: %d", len(filtered_gdf))
        if self.visualize_selected:
            self.app.send_message(
                "planner",
                "selected",
                VectorLayer(vector_layer=selected_json_data).model_dump_json(),
            )
            # logger.info("%s sent message. at %s", self.app.app_name, self.app.simulator.get_time())

    def on_simulator(self, ch, method, properties, body):
        """
        Responds to messages from simulator application(updates self.master_gdf with simulator data)

        Inputs:
            ch (Channel): The channel on which the message was received.
            method (Method): The method used to receive the message.
            properties (Properties): The properties of the message.
            body (bytes): The body of the message.

        """
        logger.info("entering appender _on_simulator") 
        master_output_copy = None   
        component_gdf = self.message_to_geojson(body)

        if component_gdf.empty:
            logger.warning("Received empty message from simulator. Skipping update.")
        else:
            # This codes updates two files with daily simulator collected data, the output file saved as geojson and in the master_components list
            logger.info("Column and data before setting index: %s", component_gdf.dtypes.to_dict())                
            self.master_gdf_all.set_index("simulator_id", inplace=True)
            logger.info("Columns and data types in master_gdf_all before update: %s", self.master_gdf_all.dtypes.to_dict())
            component_gdf.set_index("simulator_id", inplace=True)
            logger.info("Columns and data types in component_gdf before update: %s", component_gdf.dtypes.to_dict())
            # logger.info("Before update: master_gdf_combined has %d rows; component_gdf has %d rows", len(self.master_gdf_all), len(component_gdf))
            component_gdf = component_gdf.rename_geometry(
                "simulator_polygon_groundtrack"
            )
            
            # Update #1 for the master list of components (this has duplicates)
            self.master_gdf_all.update(component_gdf)
            self.master_gdf_all.reset_index(inplace=True)
            component_gdf.reset_index(inplace=True)

        # # The below geodataframe removes the duplicates after update
        # # This was done to capture the exceptional case where a observation
        # # is collected in the meantime between two runs and gets deleted
        # # during duplicate removal

        master_output_copy = self.master_gdf_all.copy()
        logger.info("Column and data before removing duplicates: %s", master_output_copy.dtypes.to_dict())
        # master_output_copy = self.remove_duplicates(master_output_copy)
        # master.geojson now holds the full ledger; each request appears once with its final status

        logger.info("Writing updated master_gdf_all to outputs/master.geojson")

        # No rebuild needed: on_planner appends to master_gdf_all directly, which keeps the simulator updates
        # # Saving the updated master_components as list of GeoDataFrames
        # # Geometry here is the planner geometry
        # self.master_components = [
        #     gpd.GeoDataFrame(
        #         group.sort_values("simulator_id"),  # sort within each group
        #         geometry="geometry",
        #         crs="EPSG:4326",
        #     ).reset_index(drop=True)
        #     for _, group in self.master_gdf_all.groupby("planner_time")
        # ]

        # logger.info("Updated master_components with %d groups based on planner_time", len(self.master_components))
        # # Decide what to write
        # if master_output_copy is None:
        #     master_output_copy = gpd.GeoDataFrame(
        #         {"geometry": gpd.GeoSeries([], dtype="geometry")},
        #         geometry="geometry",
        #         crs="EPSG:4326",
        #     )

        try:
            if "simulator_polygon_groundtrack" not in master_output_copy.columns:
                raise ValueError(
                    f"Missing simulator_polygon_groundtrack. "
                    f"Columns: {master_output_copy.columns.tolist()}"
                )

            master_output_copy["simulator_polygon_groundtrack"] = (
                master_output_copy["simulator_polygon_groundtrack"].to_wkt()
            )

            master_output_copy = master_output_copy.sort_values(
                "simulator_id"
            ).reset_index(drop=True)

            # master_output_copy = master_output_copy.reset_index(drop=True)

            master_output_copy.to_file(
                "outputs/master.geojson",
                driver="GeoJSON",
            )

            logger.info(
                "Master geojson created successfully (rows: %d)",
                len(master_output_copy),
            )

        except Exception:
            logger.exception(
                "Failed to write master.geojson; preserving existing file."
            )

        # # Write master_output_copy once; fallback to empty GeoJSON if write fails
        # try:
        #     master_output_copy["simulator_polygon_groundtrack"] = master_output_copy["simulator_polygon_groundtrack"].to_wkt()   
        #     master_output_copy = master_output_copy.reset_index()  
        #     # reseting index to avoid index column being saved in the geojson file, which was causing issues with the simulator       
        #     master_output_copy.to_file("outputs/master.geojson", driver="GeoJSON")
        #     logger.info("Master geojson file created (rows: %d)", len(master_output_copy))
        # except Exception:
        #     logger.exception("Failed to write master_output_copy; writing empty fallback.")
        #     empty = gpd.GeoDataFrame({"geometry": gpd.GeoSeries([], dtype="geometry")}, geometry="geometry", crs="EPSG:4326")
        #     empty.to_file("outputs/master.geojson", driver="GeoJSON")
        #     logger.info("Empty master geojson file saved as fallback.")
            

    def on_change(self, source, property_name, old_value, new_value):
        """
        Responds to changes in the simulator mode.

        Inputs:
            source (Simulator): The simulator that changed mode.
            property_name (str): The name of the property that changed.
            old_value (Mode): The old value of the property.
            new_value (Mode): The new value of the property.
        """
        if property_name == Simulator.PROPERTY_MODE and new_value == Mode.EXECUTING:
            logger.info(
                "Switched to EXECUTING mode. Counter and master components list initialized."
            )
        if property_name == Simulator.PROPERTY_MODE and new_value == Mode.TERMINATING:
            logger.info(
                "Switched to TERMINATING mode. Shutting down the application and saving data."
            )


    def generate_metric_file(self, date_new_format):
        """
        Generates a metric file with counts of valid and expired requests, as well as geometrically accessible requests.

        Returns:
            None
        
        """

        metrics_data = [
            {'component': 'appender', 'parameter': 'valid_requests', 'value': self.count_valid_requests},
            {'component': 'appender', 'parameter': 'expired_requests', 'value': self.count_expired_requests}
            # {'component': 'simulator', 'parameter': 'geometrically_accessible', 'value': 0}
        ]

        metrics_df = pd.DataFrame(metrics_data)

        # Ensure the outputs directory exists
        OUTPUT_DIRECTORY = "outputs/metrics"
        os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)

        # Save DataFrame to CSV inside outputs folder
        output_path = os.path.join(OUTPUT_DIRECTORY, f"metrics_{date_new_format}.csv")
        metrics_df.to_csv(output_path, index=False)


def main():
    # Load config
    config = ConnectionConfig(yaml_file="sos.yaml",app_name="appender")

    # create the managed application
    app = ManagedApplication(app_name="appender")

    # initialize the Environment object class
    environment = Environment(app,
                              set_expiration = config.rc.application_configuration['set_expiration_time'][0],
                              expiration_time = config.rc.application_configuration['expiration_time'][0]
                                )

    app.simulator.add_observer(environment)
    # add a shutdown observer to shut down after a single test case
    app.simulator.add_observer(ShutDownObserver(app))
    # start up the application on PREFIX, publish time status every 10 seconds of wallclock time
    app.start_up(
        config.rc.simulation_configuration.execution_parameters.general.prefix,
        config,
        True,
    )

    # Add a message callback to handle messages from the planner
    app.add_message_callback("planner", "selected_cells", environment.on_planner)
    app.add_message_callback("simulator", "simulator_daily", environment.on_simulator)


    # Create the metric directory in the outputs folder if it doesn't exist and save the metrics to a CSV file

    # config_rows = [
    #     {'component': 'appender', 'parameter': 'valid_requests', 'value': 0},
    #     {'component': 'appender', 'parameter': 'expired_requests', 'value': 0},
    #     {'component': 'simulator', 'parameter': 'geometrically_accessible', 'value': 0}
    # ]

    # # Create the DataFrame
    # df = pd.DataFrame(config_rows)

    # Ensure the outputs directory exists
    OUTPUT_DIRECTORY = "outputs/metrics"
    os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)

    # Wait for a signal rather than spinning. A bare `while True: pass` burns a
    # CPU core for the whole run and cannot be interrupted, so the application
    # could only ever be killed; signal.pause() returns once the shutdown
    # handler has run, letting the process exit on its own.
    signal.pause()

if __name__ == "__main__":
    main()
