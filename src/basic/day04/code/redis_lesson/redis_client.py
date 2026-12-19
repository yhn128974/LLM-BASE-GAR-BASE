import redis
import json
from base import Config, logger


class RedisClient:
    def __init__(self):
        self.logger = logger
        # 标准的redis数据库连接
        try:
            self.client = redis.StrictRedis(
                host=Config.REDIS_HOST,
                port=Config.REDIS_PORT,
                password=Config.REDIS_PASSWORD,
                db=Config.REDIS_DB,
                decode_responses=True,  # 将缓存中的字节转化为字符串
            )
            self.client.ping()
            self.logger.info("Redis 连接成功")
        except redis.RedisError as e:
            self.logger.error(f"Redis 连接失败: {e}")
            raise

    def set_data(self, key, value):
        try:
            self.client.set(key, json.dumps(value, ensure_ascii=False))
            self.logger.info(f"存储数据到 Redis: {key}")
        except redis.RedisError as e:
            self.logger.error(f"Redis 存储失败: {e}")

    def get_data(self, key):
        try:
            data = self.client.get(key)
            return json.loads(str(data)) if data else None
        except redis.RedisError as e:
            self.logger.error(f"Redis 获取失败: {e}")
            return None

    def get_answer(self, query):
        try:
            # 拼接格式为我们需要的效果
            answer = self.client.get(f"answer:{query}")
            # 判断answer的存在性
            if answer:
                self.logger.info(f"从 Redis 获取答案: {query}")
                return answer
            return None
        except redis.RedisError as e:
            self.logger.error(f"Redis 查询失败: {e}")
            return None

    def delete_key(self, key):
        try:
            deleted = self.client.delete(key)
            self.logger.info(f"删除 Redis 键: {key} (数量: {deleted})")
            return deleted
        except redis.RedisError as e:
            self.logger.error(f"Redis 删除失败: {e}")
            return 0

    def get_keys(self, pattern="*"):
        try:
            return self.client.keys(pattern)
        except redis.RedisError as e:
            self.logger.error(f"Redis 获取键列表失败: {e}")
            return []


if __name__ == "__main__":
    redis_client = RedisClient()

    # 定义一组数据
    # key = "answer:黑马程序员"
    # value = {"name": "ETHAN", "age": 20}

    # redis_client.set_data(key, value)

    # print(f"成功获取数据:{redis_client.get_data(key)}")

    keys = redis_client.get_keys()
    print(f"key:{keys}")

    # redis_client.delete_key("answer:黑马程序员")
