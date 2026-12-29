# NEU Explorer job submissions

Submit new, user-authorized Explorer jobs normally, including while the status of MGHPCC cooling remains unconfirmed. Submission does not require an official resolution notice.

If submission or execution fails, stop the affected workflow and report the issue to the user. Include the job ID if available, timestamp, partition, exact scheduler reason or error, and last saved progress. Distinguish compute-capacity or allocation failures from software errors and model memory exhaustion. Do not automatically retry, requeue, change partitions or submit fallback jobs. Wait for the user's direction before any recovery action.

Leave pending jobs in the queue and report them as pending with their scheduler reason. A resource wait is a normal queue state.

For H200 requests on Explorer, prefer the `gpu` partition over `gpu-short` regardless of expected runtime, unless the user explicitly specifies another partition.

Treat the cooling issue as unconfirmed until the [NEU Research Computing status page](https://rc.northeastern.edu/status-updates/) or an official Northeastern notice explicitly announces resolution. A partition showing as up or a general operational notice does not establish resolution.

The experiment plan is in [reproduction_plan.md](reproduction_plan.md).
