#!/bin/zsh
# Show whether the AWS machine is running (billed by the hour) or stopped (disk fee only).
DIR="${0:A:h}"
source "$DIR/aws-host.env" || { echo "Missing aws-host.env"; exit 1; }
aws ec2 describe-instances --region "$REGION" --instance-ids "$INSTANCE_ID" \
  --query 'Reservations[0].Instances[0].[State.Name,InstanceType,LaunchTime]' --output text
