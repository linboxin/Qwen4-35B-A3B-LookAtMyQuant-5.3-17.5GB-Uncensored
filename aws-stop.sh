#!/bin/zsh
# Stop the AWS machine now (billing for the machine ends; the disk fee continues).
DIR="${0:A:h}"
source "$DIR/aws-host.env" || { echo "Missing aws-host.env"; exit 1; }
aws ec2 stop-instances --region "$REGION" --instance-ids "$INSTANCE_ID" \
  --query 'StoppingInstances[0].CurrentState.Name' --output text
