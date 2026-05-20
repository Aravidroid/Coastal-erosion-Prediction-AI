import dask.dataframe as dd
import pandas as pd
import numpy as np
from pathlib import Path
import json
import os


class DataPreprocessor:
    """Preprocess cyclone track data using Dask for scalable processing."""

    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.df = None
        self.processed_data = None

    def load_data(self):
        """Load CSV using Dask."""
        self.df = dd.read_csv(
            self.csv_path,
            assume_missing=True
        )

        print(f"Loaded data with {len(self.df)} rows")
        return self

    def handle_missing_values(self):
        """Handle missing and invalid values."""

        numeric_cols = ['WIND_KTS', 'PRESSURE', 'LAT', 'LONG']

        for col in numeric_cols:
            self.df[col] = dd.to_numeric(
                self.df[col],
                errors='coerce'
            )

        # Fill missing wind values
        wind_median = self.df['WIND_KTS'].median().compute()
        self.df['WIND_KTS'] = self.df['WIND_KTS'].fillna(wind_median)

        # Fill missing pressure
        pressure_median = self.df['PRESSURE'].replace(0, np.nan).median().compute()

        self.df['PRESSURE'] = (
            self.df['PRESSURE']
            .replace(0, np.nan)
            .fillna(pressure_median)
        )

        # Fill coordinates
        self.df['LAT'] = self.df['LAT'].fillna(0)
        self.df['LONG'] = self.df['LONG'].fillna(0)

        print("Handled missing values")

        return self

    def engineer_features(self):
        """Feature engineering."""

        # Cyclone category encoding
        intensity_map = {
            'TD': 1,
            'TS': 2,
            'H1': 3,
            'H2': 4,
            'H3': 5,
            'H4': 6,
            'H5': 7,
            'L': 0
        }

        self.df['intensity'] = self.df['CAT'].map(
            intensity_map,
            meta=('CAT', 'float64')
        ).fillna(1).astype('int64')

        # Safe wind-pressure relationship
        def calculate_ratio(row):

            pressure_diff = 1013 - row['PRESSURE'] + 1

            if pressure_diff <= 0:
                return 0.0

            return row['WIND_KTS'] / pressure_diff

        self.df['wind_pressure_ratio'] = self.df.apply(
            calculate_ratio,
            axis=1,
            meta=('wind_pressure_ratio', 'float64')
        )

        # Basin encoding
        basin_map = {
            'Eastern Pacific': 1,
            'Western Atlantic': 2,
            'Eastern Atlantic': 3,
            'Western Pacific': 4,
            'Indian Ocean': 5,
            'South Pacific': 6
        }

        self.df['basin_encoded'] = self.df['BASIN'].map(
            basin_map,
            meta=('BASIN', 'float64')
        ).fillna(1).astype('int64')

        # Time features
        self.df['month'] = dd.to_numeric(
            self.df['MONTH'],
            errors='coerce'
        ).fillna(1).astype('int64')

        self.df['year'] = dd.to_numeric(
            self.df['YEAR'],
            errors='coerce'
        ).fillna(2000).astype('int64')

        # Coordinate features
        self.df['lat_abs'] = self.df['LAT'].abs()
        self.df['long_abs'] = self.df['LONG'].abs()

        # Storm energy approximation
        self.df['storm_energy'] = (
            self.df['WIND_KTS'] ** 2
        ) / 100

        print("Feature engineering completed")

        return self

    def create_erosion_risk_score(self):
        """Create synthetic erosion risk score."""

        def calculate_risk(row):

            # Wind contribution
            wind_score = min(
                row['WIND_KTS'] / 185,
                1.0
            )

            # Pressure contribution
            pressure = row['PRESSURE']

            if pressure <= 0 or pd.isna(pressure):
                pressure_score = wind_score * 0.8
            else:
                pressure_score = 1 - (
                    (pressure - 880) / 150
                )

                pressure_score = max(
                    0,
                    min(pressure_score, 1.0)
                )

            # Latitude score
            lat_score = 1 - abs(
                row['LAT'] - 22.5
            ) / 30

            lat_score = max(
                0,
                min(lat_score, 1.0)
            )

            # Longitude score
            long_score = max(
                0,
                1 - abs(row['LONG'] + 120) / 20
            )

            # Intensity score
            intensity_score = row['intensity'] / 7

            # Final weighted score
            risk_score = (
                wind_score * 0.30 +
                pressure_score * 0.25 +
                lat_score * 0.15 +
                long_score * 0.10 +
                intensity_score * 0.20
            )

            return round(risk_score * 100, 2)

        self.df['erosion_risk_score'] = self.df.apply(
            calculate_risk,
            axis=1,
            meta=('erosion_risk_score', 'float64')
        )

        print("Created erosion_risk_score feature")

        return self

    def compute_and_save(self, output_path):
        """Compute Dask dataframe and save."""

        print("Computing final dataframe...")

        self.processed_data = self.df.compute()

        os.makedirs(
            Path(output_path).parent,
            exist_ok=True
        )

        self.processed_data.to_csv(
            output_path,
            index=False
        )

        print(f"Processed data saved to {output_path}")

        return self.processed_data

    def get_stats(self):
        """Generate dataset statistics."""

        stats = {
            'total_records': int(len(self.processed_data)),
            'features_count': int(len(self.processed_data.columns)),
            'erosion_risk_mean': float(
                self.processed_data['erosion_risk_score'].mean()
            ),
            'erosion_risk_max': float(
                self.processed_data['erosion_risk_score'].max()
            ),
            'wind_kts_mean': float(
                self.processed_data['WIND_KTS'].mean()
            ),
            'pressure_mean': float(
                self.processed_data['PRESSURE'].mean()
            ),
            'intensity_distribution': {
                str(k): int(v)
                for k, v in self.processed_data[
                    'intensity'
                ].value_counts().to_dict().items()
            }
        }

        return stats


def preprocess_pipeline():
    """Run full preprocessing pipeline."""

    data_path = Path(
        "data/Historical_Tropical_Storm_Tracks.csv"
    )

    output_path = Path(
        "outputs/processed_data.csv"
    )

    preprocessor = DataPreprocessor(
        str(data_path)
    )

    processed = (
        preprocessor
        .load_data()
        .handle_missing_values()
        .engineer_features()
        .create_erosion_risk_score()
        .compute_and_save(str(output_path))
    )

    stats = preprocessor.get_stats()

    # Save stats
    os.makedirs("outputs", exist_ok=True)

    with open(
        "outputs/data_stats.json",
        'w'
    ) as f:
        json.dump(stats, f, indent=2)

    print("\n" + "=" * 50)
    print("PREPROCESSING COMPLETE")
    print("=" * 50)
    print(json.dumps(stats, indent=2))

    return processed


if __name__ == "__main__":
    preprocess_pipeline()