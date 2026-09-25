import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from rotate_graph import rotate_graph
import math
def open_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    data = {}
    data["nodes"] = deepcopy(raw["nodes"])
    data["edges"] = deepcopy(raw["edges"])
    data["metadata"] = deepcopy(raw["metadata"])
    return data

def negative_data(data):
    data = deepcopy(data)
    for edge in data['edges']:
        edge['value'] = -edge['value']
    return data

def get_file_hash(data):
    normalized_data = json.dumps(data, sort_keys=True, separators=(',', ':'))
    return hashlib.md5(normalized_data.encode('utf-8')).hexdigest()

def remove_duplicates(directory):
    directory_path = Path(directory)
    if not directory_path.is_dir():
        print(f"Error: {directory} is not a directory.")
        return

    seen_hashes = {}
    duplicate_count = 0
    total_files = 0

    print(f"Scanning {directory} for duplicates...")

    # Get all json files
    json_files = sorted(list(directory_path.glob('**/*.json')), key=lambda x: int(x.stem) if x.stem.isdigit() else x.stem)

    for file_path in json_files:
        total_files += 1
        data = open_json(file_path)
        file_hash1 = get_file_hash(data)
        data = rotate_graph(data)
        file_hash2 = get_file_hash(data)
        data = rotate_graph(data)
        file_hash3 = get_file_hash(data)
        data = rotate_graph(data)
        file_hash4 = get_file_hash(data)
        data = rotate_graph(data)
        data = negative_data(data)
        file_hash5 = get_file_hash(data)
        data = rotate_graph(data)
        file_hash6 = get_file_hash(data)
        data = rotate_graph(data)
        file_hash7 = get_file_hash(data)
        data = rotate_graph(data)
        file_hash8 = get_file_hash(data)
        hashes = [file_hash1, file_hash2, file_hash3, file_hash4, file_hash5, file_hash6, file_hash7, file_hash8]
        for file_hash in hashes:
            if file_hash in seen_hashes:
                duplicate_count += 1
                os.remove(file_path)
                break
        for file_hash in hashes:
            seen_hashes[file_hash] = file_path

    print(f"\nScan complete.")
    print(f"Total files processed: {total_files}")
    print(f"Duplicates removed: {duplicate_count}")

def clamp(n, smallest, largest):
    return max(smallest, min(n, largest))

def snap_to_pi8(directory):
    directory_path = Path(directory)
    json_files = sorted(list(directory_path.glob('*.json')), key=lambda x: int(x.stem) if x.stem.isdigit() else x.stem)
    for file_path in json_files:
        with open(file_path, 'r', encoding='utf-8') as f:
            raw = json.load(f)
        for edge in raw['edges']:
            increment = math.pi / 8
            val = edge['value']
            edge['value'] = clamp(round(val / increment) * increment, -3.14, 3.14)

        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(raw, f, indent=4)
        print(f"Snapped {file_path}")

if __name__ == "__main__":
    target_dir = os.path.join("data", "data_2")
    remove_duplicates(target_dir)
    # snap_to_pi8(target_dir)
