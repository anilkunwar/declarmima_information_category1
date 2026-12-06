"""
Laser Material Physics CSV to JSON Converter (Schema-Aware KG Edition)
- Reads Scopus-style CSV files from local 'metadatabase' folder
- Transforms raw rows into structured Knowledge Graph node formats
- Parses delimited fields (Authors, Keywords) into native JSON arrays
- Converts numeric fields (Year, Cited by) to integers safely
- Strict JSON compliance: all missing/invalid values output as `null`
"""

import streamlit as st
import pandas as pd
import json
import uuid
import os
import math
import numpy as np
from pathlib import Path
from datetime import datetime
from io import StringIO
from typing import List, Tuple, Dict, Any


def sanitize_for_json(obj):
    """Recursively replace NaN, Inf, -Inf, numpy NA, pandas NA/NaT with None."""
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    elif isinstance(obj, np.generic):
        if np.issubdtype(type(obj), np.floating) or np.issubdtype(type(obj), np.complexfloating):
            val = float(obj)
            if math.isnan(val) or math.isinf(val):
                return None
            return val
        return obj.item()
    else:
        try:
            import pandas as pd
            if pd.isna(obj) and obj is not None and not isinstance(obj, (str, bool, int, float)):
                return None
        except Exception:
            pass
        return obj


def transform_to_kg_schema(raw_record: Dict[str, Any], source_filename: str) -> Dict[str, Any]:
    """
    Transform a raw CSV row into a structured Knowledge Graph node format.
    """
    # Helper to safely parse lists from semicolon-separated strings
    def parse_list(val):
        if not val or not isinstance(val, str):
            return []
        return [item.strip() for item in val.split(';') if item.strip()]

    # Helper to safely parse integers
    def parse_int(val):
        if not val:
            return None
        try:
            return int(float(str(val).strip()))
        except (ValueError, TypeError):
            return None

    return {
        "unique_id": str(uuid.uuid4()),
        "node_type": "Publication",
        "source_file": source_filename,
        "import_timestamp": datetime.now().isoformat(),
        "properties": {
            "title": raw_record.get("Title"),
            "doi": raw_record.get("DOI"),
            "eid": raw_record.get("EID"),
            "year": parse_int(raw_record.get("Year")),
            "cited_by": parse_int(raw_record.get("Cited by")),
            "document_type": raw_record.get("Document Type"),
            "source_title": raw_record.get("Source title"),
            "authors": parse_list(raw_record.get("Authors")),
            "author_full_names": parse_list(raw_record.get("Author full names")),
            "author_ids": parse_list(raw_record.get("Author(s) ID")),
            "abstract": raw_record.get("Abstract"),
            "author_keywords": parse_list(raw_record.get("Author Keywords")),
            "index_keywords": parse_list(raw_record.get("Index Keywords")),
            "link": raw_record.get("Link"),
            "open_access": raw_record.get("Open Access")
        }
    }


def parse_csv_content(file_content: str, source_filename: str) -> List[Dict[str, Any]]:
    """Parse standard CSV content and transform into KG schema."""
    try:
        # Read CSV, force string dtype initially to prevent premature type coercion
        df = pd.read_csv(StringIO(file_content), encoding='utf-8', dtype=str, keep_default_na=False)

        # Replace empty/whitespace-only cells AND common missing-value strings with None
        df = df.replace(r'^\s*$', None, regex=True)
        df = df.replace(['NaN', 'nan', 'NAN', 'NA', 'N/A', 'null', 'NULL', 'None', 'none', ''], None)
        df = df.where(df.notna(), None)

        records = df.to_dict(orient='records')
        
        # Transform each record into the KG schema and sanitize
        kg_records = []
        for record in records:
            kg_record = transform_to_kg_schema(record, source_filename)
            kg_records.append(sanitize_for_json(kg_record))

        return kg_records
    except pd.errors.EmptyDataError:
        st.warning(f"⚠️ Empty CSV file: {source_filename}")
        return []
    except Exception as e:
        st.warning(f"⚠️ Failed to parse {source_filename}: {type(e).__name__}: {e}")
        return []


def get_csv_files_from_folder(folder_path: str) -> List[Path]:
    """Scan a folder for all .csv files."""
    normalized_path = os.path.normpath(folder_path)
    if not os.path.exists(normalized_path) or not os.path.isdir(normalized_path):
        return []

    csv_files = []
    try:
        for filename in os.listdir(normalized_path):
            if filename.lower().endswith('.csv'):
                file_full_path = os.path.join(normalized_path, filename)
                if os.path.isfile(file_full_path):
                    csv_files.append(Path(file_full_path))
    except PermissionError:
        st.warning(f"⚠️ Permission denied reading folder: {normalized_path}")
        return []

    csv_files.sort(key=lambda p: p.name)
    return csv_files


def find_metadatabase_folder() -> str:
    """Auto-detect the metadatabase folder."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, "laser-material-physics-knowledge-graph", "metadatabase"),
        os.path.join(script_dir, "metadatabase"),
        os.path.join(os.getcwd(), "laser-material-physics-knowledge-graph", "metadatabase"),
        os.path.join(os.getcwd(), "metadatabase"),
        "metadatabase",
    ]

    for path in candidates:
        normalized = os.path.normpath(path)
        if os.path.exists(normalized) and os.path.isdir(normalized):
            has_csv = any(f.lower().endswith('.csv') for f in os.listdir(normalized))
            if has_csv:
                return path
    return "metadatabase"


def process_file_from_path(file_path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Read a CSV file from disk and parse it."""
    filename = file_path.name
    try:
        content = None
        for encoding in ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    content = f.read()
                break
            except UnicodeDecodeError:
                continue

        if content is None:
            raise ValueError("Could not decode file with any supported encoding")

        records = parse_csv_content(content, filename)
        return records, {"total_records": len(records), "status": "OK" if records else "Empty"}
    except Exception as e:
        st.error(f"❌ Error reading `{filename}`: {type(e).__name__}: {e}")
        return [], {"error": f"{type(e).__name__}: {str(e)}", "total_records": 0, "status": "Error"}


def process_uploaded_files(uploaded_files: List) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Process user-uploaded files."""
    all_records: List[Dict[str, Any]] = []
    file_summaries: Dict[str, Any] = {}

    for uploaded_file in uploaded_files:
        try:
            file_bytes = uploaded_file.read()
            content = None
            for encoding in ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']:
                try:
                    content = file_bytes.decode(encoding)
                    break
                except UnicodeDecodeError:
                    continue

            if content is None:
                raise UnicodeDecodeError("utf-8", file_bytes[:100], 0, 100, "Could not decode")

            records = parse_csv_content(content, uploaded_file.name)
            all_records.extend(records)
            file_summaries[uploaded_file.name] = {"total_records": len(records), "status": "OK" if records else "Empty"}
        except Exception as e:
            st.error(f"❌ Error processing upload `{uploaded_file.name}`: {e}")
            file_summaries[uploaded_file.name] = {"error": str(e), "total_records": 0, "status": "Error"}

    return all_records, file_summaries


def deduplicate_records(records: List[Dict[str, Any]], key_field: str = 'doi') -> Tuple[List[Dict[str, Any]], int]:
    """Remove duplicate records based on a nested properties key field."""
    if not records:
        return [], 0

    seen = set()
    unique = []
    duplicates_removed = 0

    for record in records:
        # Extract from properties dict, fallback to top-level unique_id
        key = str(record.get('properties', {}).get(key_field, record.get('unique_id', ''))).strip().lower()
        
        if key and key not in seen:
            seen.add(key)
            unique.append(record)
        else:
            duplicates_removed += 1

    return unique, duplicates_removed


def format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable format."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


def main():
    st.set_page_config(
        page_title="Laser Physics KG Converter (Schema-Aware)",
        page_icon="🔬",
        layout="wide",
        menu_items={
            'Get Help': 'https://github.com/anilkunwar/declarmima_information_category1',
            'Report a bug': 'https://github.com/anilkunwar/declarmima_information_category1/issues',
            'About': "### Schema-Aware Laser Material Physics CSV to JSON Converter\n\nTransforms raw bibliographic CSVs into structured Knowledge Graph node formats (with parsed arrays and typed fields)."
        }
    )

    st.title("🔬 Laser Material Physics KG Converter (Schema-Aware)")
    st.markdown(
        "**Convert raw Scopus-style CSVs into structured Knowledge Graph JSON**\n\n"
        "**Advanced Features:**\n"
        "- ✅ Parses `Authors` and `Keywords` into native JSON arrays `[]`\n"
        "- ✅ Safely converts `Year` and `Cited by` to integers\n"
        "- ✅ Wraps data in standard `node_type` and `properties` schema\n"
        "- ✅ Auto-detects `metadatabase` folders & supports manual uploads\n"
        "- ✅ Strict JSON compliance (no bare NaN/Inf literals)"
    )

    with st.sidebar:
        st.header("⚙️ Settings")
        default_folder = find_metadatabase_folder()
        folder_path_input = st.text_input("CSV folder path", value=default_folder)

        st.subheader("🔁 Deduplication")
        enable_dedup = st.checkbox("Remove duplicate records", value=True)
        dedup_field = st.selectbox(
            "Primary key for deduplication",
            options=['doi', 'eid', 'title'],
            index=0,
            disabled=not enable_dedup,
            help="Field inside 'properties' to use as primary identifier"
        )

    st.divider()

    # Folder scanning
    st.subheader("📁 Folder Source")
    folder_csv_paths = []
    if folder_path_input:
        check_path = os.path.normpath(folder_path_input) if os.path.isabs(folder_path_input) else os.path.normpath(os.path.join(os.getcwd(), folder_path_input))
        if os.path.exists(check_path) and os.path.isdir(check_path):
            folder_csv_paths = get_csv_files_from_folder(check_path)
            if folder_csv_paths:
                st.success(f"✅ Found {len(folder_csv_paths)} CSV file(s)")
            else:
                st.info(f"ℹ️ No CSV files found in `{check_path}`")
        else:
            st.warning(f"⚠️ Folder not found: `{check_path}`")

    st.subheader("📤 Upload Additional Files")
    uploaded_files = st.file_uploader("Select CSV files", type=['csv'], accept_multiple_files=True)

    st.divider()
    if st.button("🚀 Convert & Structure to JSON", type="primary", use_container_width=True):
        all_records: List[Dict[str, Any]] = []
        total_sources = len(folder_csv_paths) + (len(uploaded_files) if uploaded_files else 0)
        
        if total_sources == 0:
            st.warning("⚠️ No source files found. Add files to the folder or upload CSV files.")
            st.stop()

        progress_bar = st.progress(0)
        processed_count = 0

        if folder_csv_paths:
            for file_path in folder_csv_paths:
                records, _ = process_file_from_path(file_path)
                all_records.extend(records)
                processed_count += 1
                progress_bar.progress(processed_count / max(total_sources, 1))

        if uploaded_files:
            upload_records, _ = process_uploaded_files(uploaded_files)
            all_records.extend(upload_records)
            processed_count += len(uploaded_files)
            progress_bar.progress(1.0)

        if enable_dedup and all_records:
            original_count = len(all_records)
            all_records, removed_count = deduplicate_records(all_records, key_field=dedup_field)
            if removed_count > 0:
                st.info(f"🔁 Deduplication: Removed {removed_count} duplicate(s), {len(all_records)} unique record(s) remaining")

        if not all_records:
            st.error("❌ No records found. Please check file formatting.")
            st.stop()

        total_records = len(all_records)
        total_json_size = len(json.dumps(all_records, ensure_ascii=False, allow_nan=False))
        st.success(f"✅ **Success!** Processed **{total_records:,} structured node(s)**")
        st.caption(f"Output size: ~{format_file_size(total_json_size)} (uncompressed)")

        # Preview using Streamlit Dataframe (much better for wide bibliographic data)
        with st.expander("🔍 Preview: First 5 Records (Flattened for viewing)", expanded=False):
            preview_data = []
            for r in all_records[:5]:
                props = r.get('properties', {})
                preview_data.append({
                    "unique_id": r['unique_id'][:8] + "...",
                    "Title": str(props.get('title', ''))[:60] + "...",
                    "Year": props.get('year'),
                    "DOI": props.get('doi'),
                    "Authors_Count": len(props.get('authors', [])),
                    "Keywords_Count": len(props.get('author_keywords', []))
                })
            st.dataframe(preview_data, use_container_width=True, hide_index=True)

        # JSON output
        st.subheader("💾 Download Combined JSON")
        combined_json = json.dumps(all_records, indent=2, ensure_ascii=False, allow_nan=False)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        st.download_button(
            label=f"⬇️ Download Structured JSON ({total_records:,} nodes)",
            data=combined_json,
            file_name=f"laser_physics_kg_nodes_{timestamp}.json",
            mime="application/json",
            use_container_width=True
        )

        # Advanced Export: Neo4j CSV Import Format
        with st.expander("🔧 Advanced Export: Neo4j / Graph Database Ready"):
            col_a, col_b = st.columns(2)
            with col_a:
                # Minified JSON for programmatic ingestion
                minified_json = json.dumps(all_records, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
                st.download_button(
                    label="⬇️ Download Minified JSON",
                    data=minified_json,
                    file_name=f"laser_physics_kg_nodes_min_{timestamp}.json",
                    mime="application/json",
                    use_container_width=True
                )
            with col_b:
                # Flatten for Neo4j LOAD CSV
                flat_records = []
                for r in all_records:
                    props = r.get('properties', {})
                    flat_records.append({
                        "unique_id": r['unique_id'],
                        "node_type": r['node_type'],
                        "title": props.get('title'),
                        "doi": props.get('doi'),
                        "year": props.get('year'),
                        "authors_array": json.dumps(props.get('authors', [])), # Store as JSON string for Neo4j apoc.convert.fromJsonList
                        "source_file": r['source_file']
                    })
                flat_df = pd.DataFrame(flat_records)
                st.download_button(
                    label="⬇️ Download Neo4j Import CSV",
                    data=flat_df.to_csv(index=False),
                    file_name=f"laser_physics_kg_neo4j_import_{timestamp}.csv",
                    mime="text/csv",
                    use_container_width=True
                )

    st.divider()
    st.caption(
        f"Laser Material Physics KG Converter (Schema-Aware) • "
        f"Working dir: {os.getcwd()} • "
        "Outputs standard `node_type` + `properties` JSON structures"
    )


if __name__ == "__main__":
    main()
