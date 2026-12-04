from jarvis.db.figshare import data

print("Downloading JARVIS materials dataset...")
print("This may take some time...\n")

dataset = data(dataset="dft_3d")

print("\nDataset downloaded successfully!")
print("Total materials:", len(dataset))

print("\nAvailable columns:")
print(dataset[0].keys())

print("\nFirst material:")
print(dataset[0])