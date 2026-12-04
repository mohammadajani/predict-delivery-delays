# Predicting delivery delays using shipment and weather data

**Cloud Development · Modular Assignment 6**

**Submitted by** mohammad husain ajani

[GitHub profile](https://github.com/mohammadajani)

## Objective and findings

Predict at dispatch whether a shipment will exceed its promised delivery time. Dispatchers can use the predicted risk to decide which shipments need review. On 1,800 chronologically held-out synthetic shipments, adding weather increased late-class F1 from **0.388 to 0.655**. At the default classifier decision rule, it caught 135 additional late shipments and produced 46 fewer false alerts.

## Architecture

```mermaid
flowchart LR
    H[Shipment CSV] --> P[Pandas validation and hourly join]
    W[Mock weather REST API] --> P
    P --> S[Private Amazon S3 bucket]
    S --> T[SageMaker training job]
    E[Amazon ECR container] --> T
    E --> M[SageMaker Serverless endpoint]
    T --> A[Model artifact in S3]
    A --> M
    D[Dispatch application] -->|IAM-authenticated request| M
    M -->|Class and late probability| D
    T --> C[CloudWatch logs]
    M --> C
```

The prototype uses a local Pandas ingestion step. A scheduled ingestion job can fetch one weather record per region per hour, save the raw responses, and stage a validated dataset in S3. The training job saves the inference pipeline and evaluation metrics as a versioned artifact. The SageMaker runtime makes the selected model available to authenticated callers.

## Data and preprocessing

The reproducible generator creates 9,000 shipment records over 60 days and serves 4,182 synthetic weather records through a Flask REST route exercised in process. The historical shipment CSV contains region, dispatch timestamp, distance, traffic index, promised duration, and actual duration. The weather JSON contains hourly temperature, humidity, and rainfall by region. The simulation treats each weather record as available at the start of its UTC hour.

Pandas left-joins on region and UTC dispatch hour and validates that each key matches at most one weather record. The match rate was **96.87%**. Weather gaps remain in the dataset and are filled using training-set feature medians, with missingness indicators available to the model. A shipment is late when actual duration exceeds promised duration. Actual duration is used only to calculate the label. Shipment IDs and join keys are excluded from the model inputs.

## Training and evaluation

The first 7,200 shipments were used for training and the final 1,800 for testing, with a split at 02:00 UTC on 18 February 2025. The test set includes 513 late shipments. Both Random Forests use 100 trees, a minimum leaf size of eight, and the same chronological split. The experiment compares a majority-class baseline, a shipment-only forest, and a forest with shipment and weather features.

| Model | Accuracy | Late precision | Late recall | Late F1 | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority class | 71.50% | 0.000 | 0.000 | 0.000 | 1,287 | 0 | 513 | 0 |
| Shipment only | 73.06% | 0.550 | 0.300 | 0.388 | 1,161 | 126 | 359 | 154 |
| Shipment and weather | 83.11% | 0.783 | 0.563 | 0.655 | 1,207 | 80 | 224 | 289 |

![Comparison of late-class precision, recall and F1](results/metrics.png)

The weather model still missed 224 of 513 late shipments. In production, choose the alert threshold on a separate validation period based on the cost of missed deliveries and dispatch review capacity. The generator deliberately increases delivery duration with rainfall, so the measured gain applies to this simulation. Verify the gain on real shipment and dispatch-time weather records before relying on the model operationally.

## Deployment and testing

The Docker image supports SageMaker training and serving. The AWS script uploads the prepared input, starts a managed training job, deploys its model artifact to a 2 GB Serverless Inference endpoint, and checks the cloud prediction against the local result. Local HTTP route tests passed for health, a valid request, and rejection of a malformed request. The valid held-out example returned class `0` and late probability `0.05194`. SageMaker training completed in Sydney (ap-southeast-2) using one ml.g6.xlarge instance with 28 billable training seconds. The SageMaker Serverless endpoint delivery-delay-7f6ee497b5 reached InService. An authenticated cloud invocation returned class 0 and late probability 0.05194071567171376, matching the notebook prediction. See [console screenshot](results/sagemaker-endpoint.jpg) and [invocation evidence](results/aws-evidence.json).

## Monthly cost estimate

Illustrative planning estimate in USD for US East (N. Virginia), before taxes and free-tier discounts. The recorded Sydney run used a different instance type and duration. These are illustrative inputs for the AWS Pricing Calculator. Weather ingestion is modeled using the included mock provider.

| Resource | Assumed monthly usage and rate | Estimated USD |
|---|---|---:|
| SageMaker training | 4 hours of ml.m5.xlarge at $0.23/hour | 0.92 |
| SageMaker Serverless compute | 100,000 calls × 0.1 seconds × $0.00004/second | 0.40 |
| Inference data processing | 1 GB × $0.016/GB | 0.02 |
| S3 Standard storage | 5 GB × assumed $0.023/GB-month | 0.12 |
| S3 requests | 1,000 writes and 10,000 reads at assumed $0.005 and $0.0004 per 1,000 | 0.01 |
| ECR image storage | 0.5 GB × assumed $0.10/GB-month | 0.05 |
| CloudWatch logs | 0.1 GB ingested and retained at assumed $0.50 and $0.03 per GB | 0.05 |
| Weather REST API | 10 regions × 24 hours × 30 days at $0 for the mock provider | 0.00 |
| **Total before rounding line items** | | **1.56** |

The subtotal before rounding is $1.563. Actual charges depend on region, measured durations, retention, training volume, network transfer and weather provider contract. Replace mock weather pricing with the selected provider’s quote before a production rollout. Rates and calculator inputs are traceable through the service pricing pages.

[SageMaker pricing](https://aws.amazon.com/sagemaker/ai/pricing/) · [S3 pricing](https://aws.amazon.com/s3/pricing/) · [ECR pricing](https://aws.amazon.com/ecr/pricing/) · [CloudWatch pricing](https://aws.amazon.com/cloudwatch/pricing/) · [AWS Pricing Calculator](https://calculator.aws/)

## Shared responsibility and optimization

AWS secures the data centers, physical hosts, and underlying managed SageMaker infrastructure. The logistics company controls data classification, IAM, encryption configuration, retention and audit review. Block public access to the S3 bucket, scope IAM roles to the required prefixes, encrypt data at rest and use TLS for API calls. Keep personal information out of model inputs and logs. Review account changes and API activity through CloudTrail.

Cache weather by region and hour, and run scheduled retraining only as often as drift and business needs justify. Measure p95 inference latency with warm and cold requests before setting a dispatch service target. Use on-demand serverless for sporadic requests, and benchmark provisioned concurrency or a real-time endpoint if cold-start latency is too high. Evaluate batch scoring when dispatch decisions happen in scheduled waves.

[AWS shared responsibility model](https://aws.amazon.com/compliance/shared-responsibility-model/) · [SageMaker Serverless Inference](https://docs.aws.amazon.com/sagemaker/latest/dg/serverless-endpoints.html)
