import os
import pandas as pd
import xml.etree.ElementTree as ET
import random

# =========================
# DATA PATHS
# =========================
BASE_DIRS = [
    "Data/Raw/pan-plagiarism-corpus-2011/external-detection-corpus",
    "Data/Raw/pan-plagiarism-corpus-2011-part2/external-detection-corpus"
]

MAX_FILES = 2000  # adjust if needed

data = []

# =========================
# READ FILE
# =========================
def read_file(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

# =========================
# GET FILES
# =========================
def get_all_xml_files(base_dir):
    xml_files = []
    for root, _, files in os.walk(base_dir):
        for file in files:
            if file.endswith(".xml"):
                xml_files.append(os.path.join(root, file))
    return xml_files

def get_all_source_files(source_dir):
    files_list = []
    for root, _, files in os.walk(source_dir):
        for file in files:
            if file.endswith(".txt"):
                files_list.append(os.path.join(root, file))
    return files_list

# =========================
# PROCESS XML (SPAN LEVEL)
# =========================
def process_xml(xml_path, source_files):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    suspicious_path = xml_path.replace(".xml", ".txt")

    if not os.path.exists(suspicious_path):
        return

    full_suspicious = read_file(suspicious_path)

    used_sources = set()
    spans_found = False

    for feature in root.findall(".//feature"):
        if feature.attrib.get("name") == "plagiarism":

            spans_found = True

            source_file = feature.attrib.get("source_reference")

            # offsets
            this_offset = int(feature.attrib.get("this_offset", 0))
            this_length = int(feature.attrib.get("this_length", 0))

            source_offset = int(feature.attrib.get("source_offset", 0))
            source_length = int(feature.attrib.get("source_length", 0))

            # find source file
            source_path = None
            for path in source_files:
                if source_file in path:
                    source_path = path
                    break

            if not source_path:
                continue

            full_source = read_file(source_path)

            # extract spans
            suspicious_span = full_suspicious[this_offset:this_offset + this_length]
            source_span = full_source[source_offset:source_offset + source_length]

            # skip very small spans
            if len(suspicious_span) < 50 or len(source_span) < 50:
                continue

            data.append({
                "text1": source_span,
                "text2": suspicious_span,
                "label": 1
            })

            used_sources.add(source_file)

    # skip files with no plagiarism
    if not spans_found:
        return

    # =========================
    # NEGATIVE SAMPLING
    # =========================
    random.shuffle(source_files)

    count = 0
    for path in source_files:
        filename = os.path.basename(path)

        if filename not in used_sources:
            text = read_file(path)

            # take random chunk
            if len(text) > 200:
                start = random.randint(0, len(text) - 200)
                text_chunk = text[start:start + 200]
            else:
                text_chunk = text

            data.append({
                "text1": text_chunk,
                "text2": suspicious_span,
                "label": 0
            })

            count += 1

        if count >= 2:
            break

# =========================
# MAIN
# =========================
def main():
    all_xml_files = []
    all_source_files = []

    for base in BASE_DIRS:
        source_dir = os.path.join(base, "source-document")
        suspicious_dir = os.path.join(base, "suspicious-document")

        print(f"Scanning: {base}")

        all_xml_files.extend(get_all_xml_files(suspicious_dir))
        all_source_files.extend(get_all_source_files(source_dir))

    print(f"\nTotal XML files: {len(all_xml_files)}")

    random.shuffle(all_xml_files)
    all_xml_files = all_xml_files[:MAX_FILES]

    print(f"Processing {len(all_xml_files)} files...\n")

    for i, xml_file in enumerate(all_xml_files):
        try:
            process_xml(xml_file, all_source_files)
        except Exception as e:
            print(f"Error: {e}")

        if i % 200 == 0:
            print(f"Processed {i}")

    df = pd.DataFrame(data)

    # =========================
    # UNDERSAMPLING BALANCE
    # =========================
    print("\nBefore balancing:")
    print(df['label'].value_counts())

    df_1 = df[df['label'] == 1]
    df_0 = df[df['label'] == 0]

    min_size = min(len(df_1), len(df_0))

    df_1 = df_1.sample(n=min_size, random_state=42)
    df_0 = df_0.sample(n=min_size, random_state=42)

    df_balanced = pd.concat([df_1, df_0]).sample(frac=1, random_state=42)

    print("\nAfter balancing:")
    print(df_balanced['label'].value_counts())

    df_balanced.to_csv("pan_span_dataset_balanced.csv", index=False)

    print(f"\n✅ Saved: pan_span_dataset_balanced.csv ({len(df_balanced)} rows)")


if __name__ == "__main__":
    main()