import logging

# 配置日志
# 设置日志格式
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


class Config:
    REDIS_HOST = "localhost"
    REDIS_PORT = 16379
    REDIS_PASSWORD = None
    REDIS_DB = 0


if __name__ == "__main__":
    print(f"REDIS_HOST:{Config.REDIS_HOST}:{Config.REDIS_PORT}")
