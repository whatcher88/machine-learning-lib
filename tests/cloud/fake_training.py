"""Shared offline SageMaker service for lifecycle and public workflow tests."""

from threading import Lock


class ServiceError(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.response = {"Error": {"Code": code, "Message": "synthetic"}}


class Training:
    def __init__(self):
        self.jobs = {}
        self.creates = []
        self.stops = []
        self.drop = False
        self.deny = False
        self.visible = True
        self.lock = Lock()

    def describe_training_job(self, *, TrainingJobName):
        with self.lock:
            if self.visible and TrainingJobName in self.jobs:
                return self.jobs[TrainingJobName].copy()
        raise ServiceError("ResourceNotFound")

    def create_training_job(self, **body):
        name = body["TrainingJobName"]
        with self.lock:
            self.creates.append(name)
            if self.deny:
                raise ServiceError("AccessDeniedException")
            if name in self.jobs:
                raise ServiceError("ResourceInUse")
            arn = "arn:aws:sagemaker:us-east-1:123456789012:training-job/" + name
            self.jobs[name] = dict(body, TrainingJobArn=arn, TrainingJobStatus="InProgress")
        if self.drop:
            raise TimeoutError("lost create response")
        return {"TrainingJobArn": arn}

    def stop_training_job(self, *, TrainingJobName):
        self.stops.append(TrainingJobName)
        self.jobs[TrainingJobName]["TrainingJobStatus"] = "Stopping"
        if self.drop:
            raise TimeoutError("lost stop response")
        return {}
