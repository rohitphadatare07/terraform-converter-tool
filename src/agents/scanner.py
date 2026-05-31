"""
Agent 1 – File Scanner
Walks the source directory recursively and reads all IaC files.
"""
import os
from pathlib import Path
from typing import List

from src.graph.state import ConversionState, FileInfo

# Extensions we care about
IaC_EXTENSIONS = {
    ".tf": "terraform",
    ".tfvars": "terraform_vars",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".hcl": "hcl",
}

# Folders to always skip
SKIP_DIRS = {
    ".git", ".terraform", "node_modules", "__pycache__",
    ".tox", "venv", ".venv", "dist", "build",
}

# Maps GCP service keywords found in YAML/JSON to their Terraform resource type.
# Only entries whose resource type the rest of the pipeline can act on are included.
_YAML_SERVICE_TO_RESOURCE: dict[str, str] = {
    "cloud-run":        "google_cloud_run_service",
    "cloudrun":         "google_cloud_run_service",
    "cloud_run":        "google_cloud_run_service",
    "cloudfunctions":   "google_cloudfunctions_function",
    "cloud-functions":  "google_cloudfunctions_function",
    "pubsub":           "google_pubsub_topic",
    "pub-sub":          "google_pubsub_topic",
    "gke":              "google_container_cluster",
    "bigquery":         "google_bigquery_dataset",
    "cloud-sql":        "google_sql_database_instance",
    "cloudsql":         "google_sql_database_instance",
    "redis":            "google_redis_instance",
    "memorystore":      "google_redis_instance",
    "artifact-registry":"google_artifact_registry_repo",
    "secret-manager":   "google_secret_manager_secret",
    "secretmanager":    "google_secret_manager_secret",
}


def _detect_gcp_resources(content: str, file_type: str) -> List[str]:
    """Return a list of GCP Terraform resource type strings found in the content."""
    found: list[str] = []
    if file_type in ("terraform", "hcl"):
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith('resource "google_'):
                # e.g. resource "google_compute_instance" "web"
                parts = stripped.split('"')
                # Expect at least: ['resource ', type, ' ', label, ...]
                if len(parts) >= 4:
                    found.append(parts[1])
    elif file_type in ("yaml", "json"):
        lower = content.lower()
        for keyword, resource_type in _YAML_SERVICE_TO_RESOURCE.items():
            if keyword in lower and resource_type not in found:
                found.append(resource_type)
    return list(set(found))


def file_scanner_agent(state: ConversionState) -> ConversionState:
    """
    LangGraph node: scan the source directory and populate discovered_files.
    This node is pure Python – no LLM call needed.
    """
    source_dir = Path(state.source_dir).resolve()

    if not source_dir.exists():
        state.errors.append(f"Source directory does not exist: {source_dir}")
        state.status = "failed"
        return state

    discovered: List[FileInfo] = []
    skipped: List[str] = []

    for root, dirs, files in os.walk(source_dir):
        # Prune unwanted directories in-place
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]

        for filename in files:
            filepath = Path(root) / filename
            ext = filepath.suffix.lower()

            if ext not in IaC_EXTENSIONS:
                skipped.append(str(filepath))
                continue

            try:
                content = filepath.read_text(encoding="utf-8", errors="replace")
            except Exception as exc:
                skipped.append(f"{filepath} (read error: {exc})")
                continue

            file_type = IaC_EXTENSIONS[ext]
            resources = _detect_gcp_resources(content, file_type)
            relative = str(filepath.relative_to(source_dir))

            discovered.append(
                FileInfo(
                    path=str(filepath),
                    relative_path=relative,
                    content=content,
                    file_type=file_type,
                    resource_types=resources,
                )
            )

    state.discovered_files = discovered
    state.total_files = len(discovered)
    state.skipped_files = skipped

    if not discovered:
        state.warnings.append(
            "No IaC files found in the source directory. "
            "Make sure it contains .tf, .yaml, .yml, .json or .hcl files."
        )

    return state
