
import time
import pandas as pd

from pathlib import Path
from document_extraction import extract_document


print("=" * 60)
print("DOCUMENT EXTRACTION TESTING")
print("STEP 14.9.3")
print("=" * 60)

BASE_DIR = Path(__file__).resolve().parent

SAMPLE_DIR = BASE_DIR / "sample_papers"

if not SAMPLE_DIR.exists():

    raise FileNotFoundError(
        "Please create the sample_papers folder."
    )

# Find supported documents.

sample_files = sorted([
    file for file in SAMPLE_DIR.iterdir()
    if file.is_file()
    and file.suffix.lower() in [".pdf", ".docx"]
    and not file.name.startswith("~$")
])

if not sample_files:

    raise FileNotFoundError(
        "No PDF or DOCX files found in sample_papers."
    )

print("\nDocuments Found:", len(sample_files))

results = []

# Test each document.

for index, file_path in enumerate(
    sample_files,
    start=1
):

    print("\n" + "=" * 60)
    print(f"DOCUMENT TEST {index}/{len(sample_files)}")
    print("=" * 60)

    print("Filename:", file_path.name)

    print(
        "File Size:",
        f"{file_path.stat().st_size / 1024:.2f} KB"
    )

    start_time = time.perf_counter()

    try:

        result = extract_document(
            file_path.read_bytes(),
            file_path.name
        )

        extraction_time = (
            time.perf_counter() - start_time
        )

        print("\nFile Type:", result["file_type"])

        if "total_pages" in result:

            print(
                "Total Pages:",
                result["total_pages"]
            )

        if "total_paragraphs" in result:

            print(
                "Total Paragraphs:",
                result["total_paragraphs"]
            )

        print("\nEXTRACTED TITLE")
        print("-" * 60)

        print(
            result["title"]
            or "Title not detected."
        )

        print("\nEXTRACTED ABSTRACT")
        print("-" * 60)

        print(
            result["abstract"]
            or "Abstract not detected."
        )

        title_words = len(
            result["title"].split()
        )

        abstract_words = len(
            result["abstract"].split()
        )

        print("\nEXTRACTION VALIDATION")

        print(
            "Title Detected:",
            result["title_detected"]
        )

        print(
            "Abstract Detected:",
            result["abstract_detected"]
        )

        print("Title Word Count:", title_words)

        print(
            "Abstract Word Count:",
            abstract_words
        )

        print(
            "Extraction Time:",
            f"{extraction_time:.4f}s"
        )

        print("\nWarnings:")

        if result["warnings"]:

            for warning in result["warnings"]:

                print("-", warning)

        else:

            print("None")

        detection_status = (
            "DETECTED"
            if result["extraction_success"]
            else "INCOMPLETE"
        )

        print(
            "\nDetection Status:",
            detection_status
        )

        print("Manual Accuracy Review: PENDING")

        results.append({
            "filename": file_path.name,
            "file_type": result["file_type"],
            "extracted_title": result["title"],
            "extracted_abstract": result["abstract"],
            "title_detected": result["title_detected"],
            "abstract_detected":
                result["abstract_detected"],
            "title_word_count": title_words,
            "abstract_word_count": abstract_words,
            "extraction_time_seconds": extraction_time,
            "warnings": "; ".join(result["warnings"]),
            "detection_status": detection_status,
            "manual_title_accuracy": "PENDING",
            "manual_abstract_accuracy": "PENDING"
        })

    except Exception as error:

        print("\nExtraction Error:", str(error))

        results.append({
            "filename": file_path.name,
            "file_type": file_path.suffix.upper()[1:],
            "extracted_title": "",
            "extracted_abstract": "",
            "title_detected": False,
            "abstract_detected": False,
            "title_word_count": 0,
            "abstract_word_count": 0,
            "extraction_time_seconds":
                time.perf_counter() - start_time,
            "warnings": str(error),
            "detection_status": "ERROR",
            "manual_title_accuracy": "NOT APPLICABLE",
            "manual_abstract_accuracy": "NOT APPLICABLE"
        })


# Save testing results.

results_df = pd.DataFrame(results)

output_path = (
    BASE_DIR / "document_extraction_test_results.csv"
)

results_df.to_csv(
    output_path,
    index=False
)

print("\n" + "=" * 60)
print("DOCUMENT EXTRACTION TEST SUMMARY")
print("=" * 60)

print("Total Documents:", len(results_df))

print(
    "PDF Documents:",
    (results_df["file_type"] == "PDF").sum()
)

print(
    "DOCX Documents:",
    (results_df["file_type"] == "DOCX").sum()
)

print(
    "Complete Detection:",
    (results_df["detection_status"] == "DETECTED").sum()
)

print(
    "Incomplete Detection:",
    (results_df["detection_status"] == "INCOMPLETE").sum()
)

print(
    "Extraction Errors:",
    (results_df["detection_status"] == "ERROR").sum()
)

print(
    "Average Extraction Time:",
    f"{results_df['extraction_time_seconds'].mean():.4f}s"
)

print("\nTEST RESULTS")

print(
    results_df[
        [
            "filename",
            "title_detected",
            "abstract_detected",
            "detection_status"
        ]
    ].to_string(index=False)
)

print(
    "\nResults Saved:",
    output_path.name
)

print("Manual Accuracy Review: PENDING")

print("Classification Model Modified: NO")

print("Streamlit Application Modified: NO")

print("\nDOCUMENT EXTRACTION TESTING COMPLETED.")
