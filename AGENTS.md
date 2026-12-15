# Temporary NEU Explorer instruction

For this project, the user requested the following during the MGHPCC cooling-related reduction in compute capacity.

Until Northeastern Research Computing explicitly announces that the issue is resolved, stop the affected run and report any compute-capacity failure to the user. Include the job ID if available, timestamp, partition, exact scheduler reason and last saved progress. Do not automatically retry, requeue, change partitions or submit fallback jobs. A job pending for resources is still queued. Leave it in place and report it as pending.

Check the [NEU Research Computing status page](https://rc.northeastern.edu/status-updates/) or an official Northeastern notice for resolution. A partition showing as up does not end this instruction. Distinguish allocation failures from software errors and model memory exhaustion.

The experiment plan is in [reproduction_plan.md](reproduction_plan.md).
