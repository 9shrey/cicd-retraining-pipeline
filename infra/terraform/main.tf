# Bootstrap Terraform for the MLOps pipeline.
#
# Provisions:
#   * S3 bucket for the model registry (with lifecycle, versioning, KMS).
#   * KMS key used by the registry bucket.
#   * IAM role assumable by GitHub Actions via OIDC (least-privilege:
#     registry RW + KMS encrypt/decrypt only).
#
# Intentionally NOT included (out of scope for this repo's IaC):
#   * Networking / VPC / EKS — managed by the Platform team's repo.
#   * Remote state backend — set via `-backend-config` at init time so this
#     module is reusable across accounts.
#
# Apply:
#   terraform init -backend-config=backends/dev.tfbackend
#   terraform apply -var-file=envs/dev.tfvars

terraform {
  required_version = ">= 1.6.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.40"
    }
  }
  backend "s3" {} # configured at init time
}

provider "aws" {
  region = var.region
  default_tags {
    tags = {
      Project   = "mlops-retraining-pipeline"
      ManagedBy = "terraform"
      Env       = var.env
    }
  }
}
