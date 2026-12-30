# Source from Bash on the launch host and inside each CSD3 worker.
# One physical cache root per campaign. A missing project mount must stop launch.
configure_csd3_project_cache() {
    local project=/rds/project/rds-8b3VcZwY7rY personal=/rds/user/ahk39/hpc-work
    local root mode device child count
    root=$(realpath -e -- "${HAPLOOM_CAMPAIGN_CACHE:-$project/users/ahk39/hpc-work-20261229/.home-storage/.cache}") || return 1
    mode=$(stat -Lc %a -- "$root") || return 1
    device=$(stat -Lc %d -- "$project") || return 1
    if [[ $root != "$project/"* || ! -d $root || ! -O $root || ! -w $root || ! -x $root ||
          $(stat -Lc %d -- "$root") != "$device" || $(stat -Lc %d -- "$personal") == "$device" ]] ||
          (( (8#$mode & 077) != 0 )); then
        printf 'Refusing an unavailable, shared or non-project CSD3 cache at %s\n' "$root" >&2
        return 1
    fi
    for child in "$root/haploom-06f" "$root/haplotype-reconstruction/suite-runs"; do
        if [[ $(realpath -m -- "$child") != "$child" ]]; then
            printf 'Refusing a redirected CSD3 cache subdirectory at %s\n' "$child" >&2
            return 1
        fi
        (umask 077 && mkdir -p -- "$child") || return 1
        [[ -O $child && -w $child && -x $child && $(stat -Lc %d -- "$child") == "$device" ]] || return 1
    done
    count=$(df --output=iused "$personal" | tail -1) || return 1
    [[ $count =~ ^[[:space:]]*[0-9]+$ ]] || return 1
    if (( count >= 100000 )); then
        printf 'Personal RDS has %d entries (target below 100000). Investigate growth and keep bulk writes on project RDS.\n' "$count" >&2
    fi
    export HAPLOOM_CAMPAIGN_CACHE="$root" XDG_CACHE_HOME="$root"
    export NUMBA_CACHE_DIR="$root/haploom-06f" HR_SUITE_RUNS="$root/haplotype-reconstruction/suite-runs"
    export PYTHONDONTWRITEBYTECODE=1
    # The suite supplies its own worker-local kernel path after preparing it.
    unset HR_SUITE_KERNEL_CACHE
    printf 'CSD3 cache %s, personal RDS %d entries\n' "$root" "$count" >&2
}
if configure_csd3_project_cache; then
    unset -f configure_csd3_project_cache
else
    unset -f configure_csd3_project_cache
    return 1
fi
