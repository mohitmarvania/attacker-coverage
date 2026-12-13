# Job control helpers, sourced by job_setup.sh: the twin lock and the early stop.
#
# Twin lock. The same work may wait in two partitions at once. The first copy to start
# takes the lock and runs; a copy that finds the lock held exits before doing anything.
# The lock is a folder (mkdir is atomic) holding the owner's job id. A requeued owner
# keeps its job id and runs on. A new job takes over only when the owner job is no
# longer active in SLURM, so a resubmission after a stop needs no manual step. If the
# owner's state cannot be read, the lock is kept.
#
# Early stop. SLURM sends USR1 to the batch shell ten minutes before the time limit
# (--signal in serve_and_run.sh). run_with_early_stop passes it on to the command, which
# starts no new work, finishes what is in progress and exits. A stop that comes before
# the command has started keeps it from starting.

# SLURM job states in which the owner may still run, padded with spaces for a whole-word match.
ACTIVE_JOB_STATES=" PENDING RUNNING REQUEUED REQUEUE_FED REQUEUE_HOLD RESIZING SUSPENDED CONFIGURING"
ACTIVE_JOB_STATES+=" COMPLETING STOPPED SIGNALING "
# EX_TEMPFAIL from sysexits.h, as in the run scripts: stopped early, run the same command again.
STOPPED_EARLY=75

# write_lock_owner <lock folder>: record this job as the owner, replacing the file in one step.
write_lock_owner() {
    echo "$SLURM_JOB_ID" > "$1/job_id.$SLURM_JOB_ID"
    mv "$1/job_id.$SLURM_JOB_ID" "$1/job_id"
}

# claim_twin_lock <lock folder>: succeeds if this job may run, and says why if not.
claim_twin_lock() {
    local lock="$1" owner state
    mkdir -p "$(dirname "$lock")"
    if mkdir "$lock" 2>/dev/null; then
        write_lock_owner "$lock"
        return 0
    fi
    owner=$(cat "$lock/job_id" 2>/dev/null || true)
    if [[ "$owner" == "$SLURM_JOB_ID" ]]; then
        return 0
    fi
    if [[ -z "$owner" ]]; then
        echo "twin lock $lock: another job is still taking it"
        return 1
    fi
    if ! state=$(sacct -n -X -P -j "$owner" -o State 2>/dev/null); then
        echo "twin lock $lock: cannot read the state of owner job $owner; keeping the lock"
        return 1
    fi
    state=${state%%[ $'\n']*}
    if [[ -z "$state" || "$ACTIVE_JOB_STATES" == *" $state "* ]]; then
        echo "twin lock $lock: owner job $owner is ${state:-unknown to sacct}"
        return 1
    fi
    # Of the jobs that find the same stale owner, only the one that makes this folder takes over.
    if ! mkdir "$lock/taken_from_$owner" 2>/dev/null; then
        echo "twin lock $lock: another job is taking over from job $owner"
        return 1
    fi
    write_lock_owner "$lock"
    echo "twin lock $lock: taken over from job $owner, which is $state"
}

STOP_REQUESTED=0
WAIT_INTERRUPTED=0
COMMAND_PID=""

on_stop_signal() {
    STOP_REQUESTED=1
    WAIT_INTERRUPTED=1
    echo "$(date -Is) USR1: the time limit is near; passing the stop signal to the command"
    if [[ -n "$COMMAND_PID" ]]; then
        kill -USR1 "$COMMAND_PID" 2>/dev/null || true
    fi
}
trap on_stop_signal USR1

# run_with_early_stop <command...>: run the command, passing a stop signal on; returns its exit code.
run_with_early_stop() {
    if (( STOP_REQUESTED )); then
        echo "$(date -Is) the time limit is near; not starting: $*"
        return "$STOPPED_EARLY"
    fi
    "$@" &
    COMMAND_PID=$!
    local code
    while :; do
        WAIT_INTERRUPTED=0
        wait "$COMMAND_PID"
        code=$?
        # A handled signal ends `wait` early; wait again for the command itself.
        (( WAIT_INTERRUPTED )) || break
    done
    COMMAND_PID=""
    return "$code"
}
