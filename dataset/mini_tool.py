import pandas as pd
import os


def make_folds(csv_file, root_dir, dest_dir):

    data = pd.read_csv(os.path.join(root_dir, csv_file), dtype = str,
                       skiprows = 0)
    dictionary = {}

    for _, row in data.iterrows():
        img = row.iloc[0]
        lab = row.iloc[1]
        dictionary[img] = lab

    for lab in dictionary.values():
        os.makedirs(os.path.join(dest_dir, lab), exist_ok = True)

    for img, lab in dictionary.items():
        os.rename(os.path.join(root_dir, "images", img) , os.path.join(dest_dir, lab, img) )

def main():

    root_dir = os.path.dirname(os.path.abspath(__file__))

    train_dir = os.path.join(root_dir, "images", "train")
    val_dir = os.path.join(root_dir, "images", "val")
    test_dir = os.path.join(root_dir, "images", "test")

    os.makedirs(train_dir, exist_ok = True)
    os.makedirs(val_dir, exist_ok = True)
    os.makedirs(test_dir, exist_ok = True)

    make_folds("test.csv", root_dir, test_dir)
    make_folds("val.csv", root_dir, val_dir)
    make_folds("train.csv", root_dir, train_dir)

main()
