import json
import os
from platform import system

from dotenv import load_dotenv

os.chdir(os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', '..', '..' 
))

ROOT = os.path.abspath(os.curdir)

load_dotenv(os.path.join(ROOT, '.env'))

CONSTRAINT = ('1', 'y', 'yes', 'true')

PATH = (os.getenv('DATA_PATH'), os.path.join(ROOT, 'DATA'))

PLATFORM_SLASH = '\\' if system().lower() == 'windows' else '/'

MODELS_PATH = os.path.join(
    PATH[0] if PATH[0] else PATH[1],
    'Models'
)

class DbConfig:
    DB_HOST = os.getenv('DB_HOST')
    DB_PORT = os.getenv('DB_PORT')

    DB_NAME = os.getenv('DB_NAME')
    DB_USER = os.getenv('DB_USER')
    DB_PASSWORD = os.getenv('DB_PASSWORD')

    DB_PERSISTENT = os.getenv('DB_PERSISTENT', default="true")
    DB_ECHO = os.getenv('DB_ECHO', default="false")

def check_cfg_file():
    data_path = PATH[0] if PATH[0] else PATH[1]

    cfg_path = os.path.join(data_path, 'Config')
    if not os.path.exists(cfg_path):
        os.makedirs(cfg_path, exist_ok=True)

    with open(os.path.join(cfg_path, 'config.json'), 'a+', encoding='UTF-8') as cfg_file:
        cfg_file.seek(0)

        return json.loads(cfg_file.read())
