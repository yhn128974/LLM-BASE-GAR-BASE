# base/config.py
# 导入配置解析库
import configparser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_FILE = BASE_DIR / "config.ini"


class Config:
    # 初始化配置，加载 config.ini 文件
    def __init__(self, config_file=DEFAULT_CONFIG_FILE):
        # 创建配置解析器
        self.config = configparser.ConfigParser()
        # 读取配置文件（显式指定 utf-8，避免 Windows 默认 gbk 报解码错误）
        self.config.read(config_file, encoding="utf-8")

        # MySQL 配置
        self.MYSQL_HOST = self.config.get("mysql", "host", fallback="localhost")
        self.MYSQL_PORT = self.config.getint("mysql", "port", fallback=3308)
        self.MYSQL_USER = self.config.get("mysql", "user", fallback="root")
        self.MYSQL_PASSWORD = self.config.get("mysql", "password", fallback="123456")
        self.MYSQL_DATABASE = self.config.get(
            "mysql", "database", fallback="subjects_kg"
        )

        # Redis 配置
        self.REDIS_HOST = self.config.get("redis", "host", fallback="localhost")
        self.REDIS_PORT = self.config.getint("redis", "port", fallback=16379)
        redis_password = self.config.get("redis", "password", fallback="").strip()
        self.REDIS_PASSWORD = redis_password or None
        self.REDIS_DB = self.config.getint("redis", "db", fallback=0)

        # 日志文件路径
        self.LOG_FILE = self.config.get(
            "logger", "log_file", fallback=str(BASE_DIR / "logs" / "app.log")
        )

# 单例模式
conf = Config()

if __name__ == "__main__":

    print(
        f"MYSQL: {conf.MYSQL_USER}@{conf.MYSQL_HOST}:{conf.MYSQL_PORT}/{conf.MYSQL_DATABASE}"
    )
    print(
        f"REDIS: {conf.REDIS_HOST}:{conf.REDIS_PORT} (db={conf.REDIS_DB}, auth={conf.REDIS_PASSWORD is not None})"
    )
    print(f"LOG_FILE: {conf.LOG_FILE}")
