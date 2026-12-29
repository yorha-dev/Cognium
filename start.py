import os
import platform as pl
import signal
import socket
import subprocess
import threading
import time

from install import check_system, error, install, install_frontend, message, success

ROOT = os.path.dirname(os.path.abspath(__file__))
PLATFORM = pl.system().lower()
ARCH = pl.machine() if pl.machine() != 'aarch64' else 'arm64'


def _load_env_file(path: str) -> None:
    """Load .env without requiring python-dotenv on first run."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        load_dotenv = None

    if load_dotenv is not None:
        load_dotenv(path)
        return

    if not os.path.isfile(path):
        return

    with open(path, encoding='UTF-8') as envfile:
        for line in envfile:
            line = line.strip()

            if not line or line.startswith('#') or '=' not in line:
                continue

            key, value = line.split('=', 1)
            key = key.strip()
            value = value.strip()

            if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
                value = value[1:-1]

            os.environ.setdefault(key, value)


_load_env_file(os.path.join(ROOT, ".env"))

def start_db():
    print(message("Initializing database..."))

    try:
        database = spawn(
            "Database",
            [
                'docker', 'compose', '-f',
                'docker-compose.db.yml', 'up'
            ],
            cwd=ROOT,
        )

        return database
    except Exception as err:
        raise SystemExit(
            error(f"Could not create database instance: {err}")
        ) from err

def start_backend(py_exe):
    print(message("Initalizing backend..."))

    try:
        backend = spawn(
            "Backend",
            [py_exe, '-m', 'fastapi', 'run', 'init.py'],
            cwd=os.path.join(ROOT, 'backend', 'app'),
        )

        return backend
    except Exception as err:
        raise SystemExit(
            error(f"Could not create backend instance: {err}")
        ) from err

def spawn(name, args, cwd):
    process = subprocess.Popen(
        args,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    threading.Thread(
        target=pipe_reader,
        args=(name, process),
        daemon=True,
    ).start()

    return process

def pipe_reader(name, process) -> None:
    for line in process.stdout:
        print(f"[{success(name)}] {line}", end="")

def wait_port(host, port, process, timeout=30) -> None:
    start = time.time()

    while time.time() - start < timeout:

        if process.poll() is not None:
            raise RuntimeError(
                error(f"Process terminated with code {process.returncode}")
            )

        try:
            with socket.create_connection((host, port), timeout=1):
                return
        except OSError:
            time.sleep(0.5)

    raise TimeoutError(error(f"Timed out waiting for {host}:{port}"))

def main() -> None:
    check_system()

    database = None
    backend = None

    if os.getcwd() != ROOT:
        os.chdir(ROOT)

    python_venv = os.path.join(
        ROOT,
        '.venv',
        'Scripts' if PLATFORM == 'windows' else 'bin',
        'python.exe' if PLATFORM == 'windows' else 'python'
    )

    if not os.path.exists(python_venv):
        print(error("venv not found."))

        install()

    index_path = os.path.join(ROOT, 'frontend', 'web', 'index.html')

    if not os.path.exists(index_path):
        print(error("frontend not found."))

        install_frontend()

    if os.getenv('DB_PERSISTENT', default='true').strip().lower() in ('1', 'y', 'yes', 'true'):
        database = start_db()

        try:
            port = int(os.getenv('DB_PORT', '5432'))
            wait_port("127.0.0.1", port, database, timeout=120)
        except (TimeoutError, RuntimeError) as err:
            if database:
                database.send_signal(
                    signal.CTRL_BREAK_EVENT
                    if PLATFORM == 'windows'
                    else signal.SIGINT
                )

            raise err

    backend = start_backend(python_venv)

    try:
        wait_port('127.0.0.1', 8000, backend)
    except (TimeoutError, RuntimeError) as err:
        if backend:
            backend.send_signal(
                signal.CTRL_BREAK_EVENT
                if PLATFORM == 'windows'
                else signal.SIGINT
            )

        if database:
            database.send_signal(
                signal.CTRL_BREAK_EVENT
                if PLATFORM == 'windows'
                else signal.SIGINT
            )

        raise err

    print(success("All done"))

    try:
        if database:
            database.wait()

        backend.wait()

    except KeyboardInterrupt:
        print('Keyboard interruption. Aborting...')

        if PLATFORM == 'windows':
            if backend:
                backend.send_signal(signal.CTRL_BREAK_EVENT)

            if database:
                database.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            if backend:
                backend.send_signal(signal.SIGINT)

            if database:
                database.send_signal(signal.SIGINT)

if __name__ == "__main__":
    main()
