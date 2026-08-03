#!/usr/bin/env bash

# Resolve project root directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

PID_FILE="$SCRIPT_DIR/logs/service.pid"
LOG_FILE="$SCRIPT_DIR/logs/app.log"

PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="python3"
fi

ensure_logs_dir() {
    mkdir -p "$SCRIPT_DIR/logs"
}

get_pid() {
    if [ -f "$PID_FILE" ]; then
        cat "$PID_FILE"
    fi
}

is_running() {
    local pid
    pid=$(get_pid)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
        return 0
    else
        return 1
    fi
}

start_service() {
    ensure_logs_dir
    if is_running; then
        echo "Service is already running (PID: $(get_pid))."
        return 0
    fi

    echo "Running model downloader..."
    $PYTHON_BIN scripts/download_models.py
    if [ $? -ne 0 ]; then
        echo "Model download failed. Aborting service start."
        exit 1
    fi

    echo "Starting NER Guardrails service..."
    (setsid "$PYTHON_BIN" main.py >/dev/null 2>&1 &)
    sleep 3
    local new_pid
    new_pid=$(pgrep -f "$PYTHON_BIN main.py" | head -n 1)
    if [ -n "$new_pid" ]; then
        echo "$new_pid" > "$PID_FILE"
    fi

    sleep 2
    if is_running; then
        echo "Service started successfully (PID: $new_pid)."
        echo "Logging to: $LOG_FILE"
    else
        echo "Failed to start service. Check $LOG_FILE for details."
        rm -f "$PID_FILE" 2>/dev/null
        exit 1
    fi
}

stop_service() {
    if is_running; then
        local pid
        pid=$(get_pid)
        echo "Stopping service (PID: $pid)..."
        kill "$pid" 2>/dev/null
        
        local count=0
        while kill -0 "$pid" 2>/dev/null; do
            sleep 1
            count=$((count + 1))
            if [ $count -ge 10 ]; then
                echo "Process did not stop gracefully; sending SIGKILL..."
                kill -9 "$pid" 2>/dev/null
                break
            fi
        done
        rm -f "$PID_FILE"
        echo "Service stopped."
    else
        echo "Service is not running."
        rm -f "$PID_FILE" 2>/dev/null
    fi
}

status_service() {
    if is_running; then
        echo "Service status: RUNNING (PID: $(get_pid))"
    else
        echo "Service status: STOPPED"
    fi
}

show_logs() {
    ensure_logs_dir
    if [ -f "$LOG_FILE" ]; then
        echo "Tailing logs from $LOG_FILE (Press Ctrl+C to exit)..."
        tail -f "$LOG_FILE"
    else
        echo "No log file found at $LOG_FILE"
    fi
}

case "$1" in
    start)
        start_service
        ;;
    stop)
        stop_service
        ;;
    restart)
        stop_service
        sleep 1
        start_service
        ;;
    status)
        status_service
        ;;
    logs)
        show_logs
        ;;
    *)
        echo "Usage: $0 {start|stop|restart|status|logs}"
        exit 1
        ;;
esac
