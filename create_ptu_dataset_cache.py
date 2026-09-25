from dataset import PhysicEngineDataset


if __name__ == "__main__":
    dataset = PhysicEngineDataset("data/data_2", shuffle_seed=None)
    print("Dataset length: ", len(dataset))
    print("Points shape: ", dataset[0][0].shape)
    print("Theta shape: ", dataset[0][1].shape)
    print("Done!")
