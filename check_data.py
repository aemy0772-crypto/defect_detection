from pathlib import Path

data = Path("casting_data/casting_data")

for split in ["train", "test"]:
    for label in ["def_front", "ok_front"]:
        count = len(list((data / split / label).glob("*.jpeg")))
        print(split, label, count)