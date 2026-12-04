#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export AWS_PAGER=""
REGION="us-east-1"
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REPOSITORY="mod6-delivery-delay"
BUCKET="mod6-delivery-delay-${ACCOUNT}-${REGION}"
ROLE_NAME="Mod6DeliveryDelaySageMaker"
REGISTRY="${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com"
IMAGE="${REGISTRY}/${REPOSITORY}:submission-v1"

test -f data/prepared.csv
test -f results/metrics.json
docker info >/dev/null
python3 -c 'import boto3' || python3 -m pip install --user boto3

if ! aws s3api head-bucket --bucket "$BUCKET" --region "$REGION" 2>/dev/null; then
    aws s3api create-bucket --bucket "$BUCKET" --region "$REGION" >/dev/null
fi
aws s3api put-public-access-block --bucket "$BUCKET" --region "$REGION" \
    --public-access-block-configuration \
    BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true

if ! aws ecr describe-repositories --repository-names "$REPOSITORY" --region "$REGION" >/dev/null 2>&1; then
    aws ecr create-repository --repository-name "$REPOSITORY" --region "$REGION" >/dev/null
fi
if ! aws ecr describe-images --repository-name "$REPOSITORY" --image-ids imageTag=submission-v1 \
    --region "$REGION" >/dev/null 2>&1; then
    aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$REGISTRY"
    docker build --platform linux/amd64 --tag "$IMAGE" .
    docker push "$IMAGE"
fi

if [[ -n "${SAGEMAKER_ROLE_ARN:-}" ]]; then
    ROLE_ARN="$SAGEMAKER_ROLE_ARN"
else
    if ! aws iam get-role --role-name "$ROLE_NAME" >/dev/null 2>&1; then
        aws iam create-role --role-name "$ROLE_NAME" --assume-role-policy-document \
            '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"sagemaker.amazonaws.com"},"Action":"sts:AssumeRole"}]}' \
            >/dev/null
    fi
    POLICY=$(cat <<EOF
{"Version":"2012-10-17","Statement":[
{"Effect":"Allow","Action":["s3:ListBucket","s3:GetBucketLocation"],"Resource":"arn:aws:s3:::$BUCKET"},
{"Effect":"Allow","Action":["s3:GetObject","s3:PutObject","s3:AbortMultipartUpload"],"Resource":"arn:aws:s3:::$BUCKET/delivery-delay-*/*"},
{"Effect":"Allow","Action":"ecr:GetAuthorizationToken","Resource":"*"},
{"Effect":"Allow","Action":["ecr:BatchCheckLayerAvailability","ecr:BatchGetImage","ecr:GetDownloadUrlForLayer"],"Resource":"arn:aws:ecr:$REGION:$ACCOUNT:repository/$REPOSITORY"},
{"Effect":"Allow","Action":["logs:CreateLogGroup","logs:CreateLogStream","logs:DescribeLogStreams","logs:PutLogEvents"],"Resource":"arn:aws:logs:$REGION:$ACCOUNT:log-group:/aws/sagemaker/*"},
{"Effect":"Allow","Action":"cloudwatch:PutMetricData","Resource":"*","Condition":{"StringLike":{"cloudwatch:namespace":["AWS/SageMaker","/aws/sagemaker/*"]}}}
]}
EOF
)
    aws iam put-role-policy --role-name "$ROLE_NAME" --policy-name Mod6ProjectResources \
        --policy-document "$POLICY"
    ROLE_ARN=$(aws iam get-role --role-name "$ROLE_NAME" --query Role.Arn --output text)
    sleep 15
fi

python3 -u deploy.py --region "$REGION" --bucket "$BUCKET" --image "$IMAGE" --role "$ROLE_ARN"
ENDPOINT=$(python3 -c 'import json; print(json.load(open("results/aws-evidence.json"))["endpoint"])')
printf '\nEndpoint console: https://%s.console.aws.amazon.com/sagemaker/home?region=%s#/endpoints/%s\n' \
    "$REGION" "$REGION" "$ENDPOINT"
printf 'CloudShell evidence: %s/results/aws-evidence.json\n' "$PWD"
