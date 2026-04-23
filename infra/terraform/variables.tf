variable "region" {
  description = "AWS region."
  type        = string
  default     = "us-east-1"
}

variable "env" {
  description = "Environment name (dev/staging/prod)."
  type        = string
  validation {
    condition     = contains(["dev", "staging", "prod"], var.env)
    error_message = "env must be one of dev, staging, prod."
  }
}

variable "registry_bucket_name" {
  description = "S3 bucket name for model artifacts. Must be globally unique."
  type        = string
}

variable "github_org" {
  description = "GitHub organisation that owns the repo (for OIDC trust)."
  type        = string
}

variable "github_repo" {
  description = "Repository name (without org)."
  type        = string
}

variable "github_branch" {
  description = "Branch allowed to assume the deploy role. Use 'main' in prod."
  type        = string
  default     = "main"
}
