from utils.feature_engineering import extract_features

input_file = "data/band_gap_clean.csv"
output_file = "data/band_gap_features.csv"

extract_features(input_file, output_file)