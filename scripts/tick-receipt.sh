# Shared, opt-in checkout/exit receipt. Source from a wrapper that holds the
# repository flock. The reader never starts work or exposes raw cron logs.
# Only the two wrappers supply the receipt kind; no task args are recorded.

tick_option() {
    tick_file="$1"
    shift
    if [ "$1" = --read-receipt ]; then
        [ "$#" -eq 1 ] || exit 2
        tick_read
        exit $?
    fi
    record_tick=true
}

tick_valid() {
    local sha='^[0-9a-f]{40}([0-9a-f]{24})?$' utc='^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$'
    [[ "$1" =~ $sha && "$2" =~ $sha && "$3" =~ $utc && "$4" =~ $utc &&
       "$6" =~ ^(0|[1-9][0-9]{0,2})$ && "$6" -le 255 ]] || return 1
    case "$5:$6" in
        completed:0|skipped:0) return 0 ;;
        failed:0) return 1 ;;
        failed:*) return 0 ;;
        *) return 1 ;;
    esac
}

tick_read() {
    local version before after started finished status rc extra
    if [[ -f "$tick_file" && ! -L "$tick_file" ]] &&
        IFS=' ' read -r -n 256 version before after started finished status rc extra < "$tick_file" &&
        [[ "$version" == 1 && -z "$extra" ]] && tick_valid "$before" "$after" "$started" "$finished" "$status" "$rc"; then
        printf 'schema=1\nbefore=%s\nafter=%s\nstarted_utc=%s\nfinished_utc=%s\nstatus=%s\nexit_code=%s\n' \
            "$before" "$after" "$started" "$finished" "$status" "$rc"
    else
        echo "tick receipt: no valid completed record" >&2
        return 1
    fi
}

tick_publish() {
    local rc="$1" after finished temporary
    after="$(git rev-parse --verify HEAD 2>/dev/null)" || return 1
    finished="$(date -u '+%Y-%m-%dT%H:%M:%SZ')" || return 1
    if [ "$rc" -ne 0 ]; then tick_status=failed; fi
    tick_valid "$tick_before" "$after" "$tick_started" "$finished" "$tick_status" "$rc" || return 1
    temporary="$(mktemp "$tick_file.XXXXXX")" || return 1
    if ! printf '1 %s %s %s %s %s %s\n' "$tick_before" "$after" "$tick_started" "$finished" "$tick_status" "$rc" > "$temporary" ||
        ! mv -fT -- "$temporary" "$tick_file"; then
        rm -f -- "$temporary"
        return 1
    fi
}

tick_begin() {
    tick_before="$(git rev-parse --verify HEAD 2>/dev/null)" || return 1
    tick_started="$(date -u '+%Y-%m-%dT%H:%M:%SZ')" || return 1
    tick_status=skipped
    trap 'tick_rc=$?; trap - EXIT; tick_publish "$tick_rc" || echo "tick receipt: write failed" >&2; exit "$tick_rc"' EXIT
}

# A successful --ff-only merge also accepts a local tip that is *ahead*.
# Recording mode must not treat that as the fetched revision.
tick_pin_fetch() {
    tick_target="$(git rev-parse --verify 'FETCH_HEAD^{commit}' 2>/dev/null)" &&
        git merge-base --is-ancestor HEAD "$tick_target" 2>/dev/null
}

tick_stop() {
    local code="$1"
    trap '' TERM INT
    kill -TERM "$tick_child" 2>/dev/null || :
    wait "$tick_child" 2>/dev/null || :
    exit "$code"
}

tick_run() {
    local code
    "$@" &
    tick_child=$!
    trap 'tick_stop 143' TERM
    trap 'tick_stop 130' INT
    wait "$tick_child"
    code=$?
    trap - TERM INT
    if [ "$code" -eq 0 ]; then tick_status=completed; fi
    return "$code"
}
