"""Train and deploy using an existing S3 bucket, ECR image, and SageMaker role."""

import argparse
import json
import math
from pathlib import Path
from uuid import uuid4

import boto3


def deploy(args, session):
    sm = session.client("sagemaker")
    name = f"delivery-delay-{uuid4().hex[:10]}"
    prefix = f"{name}/input"
    print(f"Cloud resource name: {name}", flush=True)
    session.client("s3").upload_file(
        "data/prepared.csv", args.bucket, f"{prefix}/prepared.csv",
        ExtraArgs={"ServerSideEncryption": "AES256"},
    )
    sm.create_training_job(
        TrainingJobName=name,
        AlgorithmSpecification={"TrainingImage": args.image, "TrainingInputMode": "File"},
        RoleArn=args.role,
        InputDataConfig=[{
            "ChannelName": "training",
            "DataSource": {"S3DataSource": {
                "S3DataType": "S3Prefix", "S3Uri": f"s3://{args.bucket}/{prefix}/",
                "S3DataDistributionType": "FullyReplicated",
            }},
        }],
        OutputDataConfig={"S3OutputPath": f"s3://{args.bucket}/{name}/output/"},
        ResourceConfig={"InstanceType": "ml.m5.xlarge", "InstanceCount": 1, "VolumeSizeInGB": 10},
        StoppingCondition={"MaxRuntimeInSeconds": 900},
    )
    sm.get_waiter("training_job_completed_or_stopped").wait(TrainingJobName=name)
    job = sm.describe_training_job(TrainingJobName=name)
    if job["TrainingJobStatus"] != "Completed":
        raise RuntimeError(f"Training did not complete: {job.get('FailureReason', job['TrainingJobStatus'])}")

    sm.create_model(
        ModelName=name, ExecutionRoleArn=args.role,
        PrimaryContainer={"Image": args.image, "ModelDataUrl": job["ModelArtifacts"]["S3ModelArtifacts"]},
    )
    sm.create_endpoint_config(EndpointConfigName=name, ProductionVariants=[{
        "VariantName": "AllTraffic", "ModelName": name,
        "ServerlessConfig": {"MemorySizeInMB": 2048, "MaxConcurrency": 5},
    }])
    sm.create_endpoint(EndpointName=name, EndpointConfigName=name)
    sm.get_waiter("endpoint_in_service").wait(EndpointName=name)
    local = json.loads(Path("results/metrics.json").read_text(encoding="utf-8"))
    runtime = session.client("sagemaker-runtime")
    response = runtime.invoke_endpoint(
        EndpointName=name, ContentType="application/json",
        Body=json.dumps(local["sample_request"]).encode("utf-8"),
    )
    prediction = json.loads(response["Body"].read())
    expected = local["sample_prediction"]
    match = prediction["late"] == expected["late"] and math.isclose(
        prediction["late_probability"], expected["late_probability"], abs_tol=1e-6
    )
    evidence = {
        "region": args.region, "training_job": name, "training_status": job["TrainingJobStatus"],
        "endpoint": name, "endpoint_status": sm.describe_endpoint(EndpointName=name)["EndpointStatus"],
        "request": local["sample_request"], "response": prediction,
        "matches_local_prediction": match,
    }
    Path("results/aws-evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2))
    if not match:
        raise RuntimeError("Cloud response differed from the local prediction")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--role", required=True)
    args = parser.parse_args()
    deploy(args, boto3.Session(region_name=args.region))


if __name__ == "__main__":
    main()
