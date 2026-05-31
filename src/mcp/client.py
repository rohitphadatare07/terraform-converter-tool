"""
AWS Knowledge MCP Client

Queries two AWS Labs MCP servers at conversion time:
  - awslabs.aws-documentation-mcp-server  → live AWS service docs
  - awslabs.terraform-mcp-server          → Terraform AWS provider resource docs

Both servers are launched via `npx` (Node.js required on PATH).
On first run, npm packages download automatically and are cached by npm.

The public API is fully synchronous so existing sync agent code needs no changes.
Async work is isolated to a background thread to avoid event-loop conflicts.

Graceful degradation: if either server is unavailable (Node not installed,
network error, timeout), the function returns "" and agents continue without it.
"""
import asyncio
import concurrent.futures
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# GCP resource type → (aws_terraform_type, human_readable_service_name)
# ---------------------------------------------------------------------------
_GCP_TO_AWS: dict[str, tuple[str, str]] = {
    "google_compute_instance":              ("aws_instance",                        "Amazon EC2 Instance"),
    "google_compute_network":               ("aws_vpc",                             "Amazon VPC"),
    "google_compute_subnetwork":            ("aws_subnet",                          "Amazon VPC Subnet"),
    "google_compute_firewall":              ("aws_security_group",                  "AWS Security Group"),
    "google_compute_router":                ("aws_route_table",                     "Amazon VPC Route Table"),
    "google_compute_global_address":        ("aws_eip",                             "AWS Elastic IP"),
    "google_compute_disk":                  ("aws_ebs_volume",                      "Amazon EBS Volume"),
    "google_compute_image":                 ("aws_ami",                             "Amazon Machine Image"),
    "google_compute_instance_group":        ("aws_autoscaling_group",               "AWS Auto Scaling Group"),
    "google_compute_instance_template":     ("aws_launch_template",                 "AWS Launch Template"),
    "google_compute_managed_ssl_certificate": ("aws_acm_certificate",              "AWS ACM Certificate"),
    "google_compute_ssl_certificate":       ("aws_acm_certificate",                 "AWS ACM Certificate"),
    "google_compute_target_https_proxy":    ("aws_lb_listener",                     "AWS ALB Listener"),
    "google_compute_url_map":               ("aws_lb_listener_rule",                "AWS ALB Listener Rule"),
    "google_compute_backend_service":       ("aws_lb_target_group",                 "AWS ALB Target Group"),
    "google_compute_health_check":          ("aws_lb_target_group",                 "AWS ALB Target Group Health Check"),
    "google_compute_forwarding_rule":       ("aws_lb",                              "AWS Application Load Balancer"),
    "google_container_cluster":             ("aws_eks_cluster",                     "Amazon EKS Cluster"),
    "google_container_node_pool":           ("aws_eks_node_group",                  "Amazon EKS Node Group"),
    "google_sql_database_instance":         ("aws_db_instance",                     "Amazon RDS Instance"),
    "google_sql_database":                  ("aws_db_instance",                     "Amazon RDS Database"),
    "google_storage_bucket":                ("aws_s3_bucket",                       "Amazon S3 Bucket"),
    "google_bigquery_dataset":              ("aws_glue_catalog_database",           "AWS Glue Catalog Database"),
    "google_bigquery_table":                ("aws_glue_catalog_table",              "AWS Glue Catalog Table"),
    "google_pubsub_topic":                  ("aws_sns_topic",                       "Amazon SNS Topic"),
    "google_pubsub_subscription":           ("aws_sqs_queue",                       "Amazon SQS Queue"),
    "google_cloud_run_service":             ("aws_ecs_service",                     "Amazon ECS Fargate Service"),
    "google_cloudfunctions_function":       ("aws_lambda_function",                 "AWS Lambda Function"),
    "google_cloudfunctions2_function":      ("aws_lambda_function",                 "AWS Lambda Function"),
    "google_iam_member":                    ("aws_iam_role_policy_attachment",      "AWS IAM Policy"),
    "google_project_iam_binding":           ("aws_iam_policy",                      "AWS IAM Policy"),
    "google_kms_key_ring":                  ("aws_kms_key",                         "AWS KMS Key"),
    "google_kms_crypto_key":                ("aws_kms_key",                         "AWS KMS Key"),
    "google_secret_manager_secret":         ("aws_secretsmanager_secret",           "AWS Secrets Manager"),
    "google_dns_managed_zone":              ("aws_route53_zone",                    "Amazon Route 53 Hosted Zone"),
    "google_dns_record_set":                ("aws_route53_record",                  "Amazon Route 53 Record"),
    "google_redis_instance":                ("aws_elasticache_replication_group",   "Amazon ElastiCache Redis"),
    "google_artifact_registry_repo":        ("aws_ecr_repository",                  "Amazon ECR Repository"),
    "google_logging_metric":                ("aws_cloudwatch_log_metric_filter",    "Amazon CloudWatch Metric Filter"),
    "google_monitoring_alert_policy":       ("aws_cloudwatch_metric_alarm",         "Amazon CloudWatch Alarm"),
}


def resolve_aws_targets(gcp_resource_types: list[str]) -> list[tuple[str, str]]:
    """
    Map GCP resource type strings to unique (aws_tf_type, service_name) pairs.
    Unknown GCP types are ignored.
    """
    seen: set[str] = set()
    result: list[tuple[str, str]] = []
    for gcp_type in gcp_resource_types:
        entry = _GCP_TO_AWS.get(gcp_type)
        if entry and entry[0] not in seen:
            seen.add(entry[0])
            result.append(entry)
    return result


# ---------------------------------------------------------------------------
# Async helpers
# ---------------------------------------------------------------------------

async def _query_terraform_docs(aws_targets: list[tuple[str, str]]) -> list[str]:
    """
    Fetch Terraform AWS provider docs for each target resource type.
    Tries SearchProviderDocs first, falls back to GetProviderDocs if available.
    Returns a list of formatted context strings.
    """
    from langchain_mcp_adapters.client import MultiServerMCPClient

    results: list[str] = []
    try:
        async with MultiServerMCPClient({
            "terraform": {
                "command": "npx",
                "args": ["-y", "awslabs.terraform-mcp-server@latest"],
                "transport": "stdio",
            }
        }) as client:
            tools = {t.name: t for t in client.get_tools()}

            for aws_type, service_name in aws_targets[:5]:  # cap to avoid slow prompts
                raw = ""
                # Try SearchProviderDocs
                if "SearchProviderDocs" in tools:
                    try:
                        raw = str(await tools["SearchProviderDocs"].ainvoke({
                            "resourceType": aws_type,
                        }))
                    except Exception:
                        pass
                # Fallback: GetProviderDocs
                if not raw and "GetProviderDocs" in tools:
                    try:
                        raw = str(await tools["GetProviderDocs"].ainvoke({
                            "resourceType": aws_type,
                        }))
                    except Exception:
                        pass

                if raw.strip():
                    results.append(
                        f"#### Terraform AWS provider — `{aws_type}` ({service_name})\n{raw.strip()}"
                    )
    except Exception as exc:
        logger.debug("Terraform MCP server error: %s", exc)

    return results


async def _query_aws_docs(aws_targets: list[tuple[str, str]]) -> list[str]:
    """
    Fetch live AWS documentation for each target service.
    Returns a list of formatted context strings.
    """
    from langchain_mcp_adapters.client import MultiServerMCPClient

    results: list[str] = []
    try:
        async with MultiServerMCPClient({
            "aws-docs": {
                "command": "npx",
                "args": ["-y", "awslabs.aws-documentation-mcp-server@latest"],
                "transport": "stdio",
            }
        }) as client:
            tools = {t.name: t for t in client.get_tools()}

            for aws_type, service_name in aws_targets[:4]:
                raw = ""
                if "search_documentation" in tools:
                    try:
                        raw = str(await tools["search_documentation"].ainvoke({
                            "searchPhrase": f"Terraform {service_name} configuration best practices",
                        }))
                    except Exception:
                        pass

                if raw.strip():
                    results.append(
                        f"#### AWS Documentation — {service_name}\n{raw.strip()}"
                    )
    except Exception as exc:
        logger.debug("AWS Documentation MCP server error: %s", exc)

    return results


async def _fetch_all(gcp_resource_types: list[str]) -> str:
    """
    Run both MCP queries concurrently and merge results into a single
    context block ready to be injected into an LLM prompt.
    """
    aws_targets = resolve_aws_targets(gcp_resource_types)
    if not aws_targets:
        return ""

    tf_results, doc_results = await asyncio.gather(
        _query_terraform_docs(aws_targets),
        _query_aws_docs(aws_targets),
        return_exceptions=True,
    )

    parts: list[str] = []

    if isinstance(tf_results, list) and tf_results:
        parts.append("### Terraform Registry — AWS Provider Reference\n")
        parts.extend(tf_results)

    if isinstance(doc_results, list) and doc_results:
        parts.append("\n### AWS Official Documentation\n")
        parts.extend(doc_results)

    return "\n\n".join(parts) if parts else ""


# ---------------------------------------------------------------------------
# Public synchronous API
# ---------------------------------------------------------------------------

def fetch_aws_knowledge(gcp_resource_types: list[str], timeout: int = 120) -> str:
    """
    Fetch live AWS + Terraform documentation for the given GCP resource types.

    This is the single entry point for all agents.  It is **synchronous** —
    async work runs in an isolated thread so existing sync nodes are unaffected.

    Returns an enriched context string (may be empty if MCP is unavailable).

    Args:
        gcp_resource_types: List of GCP resource type strings found in source files.
        timeout: Maximum seconds to wait for MCP responses.
    """
    if not gcp_resource_types:
        return ""

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(asyncio.run, _fetch_all(gcp_resource_types))
            context = future.result(timeout=timeout)
            if context:
                logger.info("AWS Knowledge MCP: enrichment context fetched")
            return context or ""
    except concurrent.futures.TimeoutError:
        logger.warning("AWS Knowledge MCP: timed out after %ds — continuing without enrichment", timeout)
        return ""
    except Exception as exc:
        logger.debug("AWS Knowledge MCP unavailable (%s) — continuing without enrichment", exc)
        return ""
