output "registry_bucket" {
  description = "S3 bucket name for the model registry."
  value       = aws_s3_bucket.registry.id
}

output "registry_kms_key_arn" {
  description = "KMS key ARN encrypting the registry bucket."
  value       = aws_kms_key.registry.arn
}

output "gha_deploy_role_arn" {
  description = "IAM role ARN GitHub Actions assumes via OIDC."
  value       = aws_iam_role.gha_deploy.arn
}
