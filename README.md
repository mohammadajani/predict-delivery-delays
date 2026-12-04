# Delivery delay prediction on AWS

**Submitted by** mohammad husain ajani

[GitHub profile](https://github.com/mohammadajani)

Start with [the technical report](report.md). The included [notebook](assignment.ipynb) reproduces the datasets, models, and local inference demonstration.

## Run locally

```powershell
python -m pip install -r requirements.txt
python project.py demo
```

The demo generates both inputs, checks the HTTP serving contract in process, and writes the fitted model and metrics to `results/`. To serve over HTTP locally, run `python project.py serve --model-dir results`. The development server listens on port 8080.

## Deploy to AWS

Use an authenticated AWS account with an existing private S3 bucket, an ECR repository, and a SageMaker execution role in the same region. The execution role needs access to the project’s S3 input and output locations and ECR image. The caller needs permission to upload the input, operate SageMaker resources, invoke the endpoint, and pass that execution role.

1. Run the local demo and install the AWS SDK with `python -m pip install boto3`.
2. Build the container with `docker build --platform linux/amd64 -t delivery-delay .`. Authenticate Docker to ECR, tag the image with your ECR repository URI and a fixed release tag, and push it.
3. Run `python deploy.py --region us-east-1 --bucket YOUR_BUCKET --image YOUR_ECR_IMAGE_URI_WITH_TAG --role YOUR_SAGEMAKER_EXECUTION_ROLE_ARN`.
4. Attach `results/aws-evidence.json` and capture the SageMaker console showing the endpoint `InService`. Include the endpoint response and the comparison to local inference.
5. After collecting evidence, delete the demo endpoint, its endpoint configuration, and its model, in that order. The CLI commands are `aws sagemaker delete-endpoint --endpoint-name NAME`, `aws sagemaker delete-endpoint-config --endpoint-config-name NAME`, and `aws sagemaker delete-model --model-name NAME`. Supply your deployment region for each. The script prints the resource name at startup so resources can also be located after a partial deployment. Remove demo S3 objects and the ECR test image when you no longer need them.

The AWS run creates billable resources. Local evaluation and route tests passed. The container was built and published to ECR in Sydney. SageMaker training completed, the endpoint reached InService, and the cloud invocation matched the notebook. See [console screenshot](results/sagemaker-endpoint.jpg) and [invocation evidence](results/aws-evidence.json).

[AWS custom training container contract](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-training-algo-dockerfile.html) · [AWS custom inference container contract](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-inference-code.html)
