import redis

r = redis.Redis(host="localhost", port=16379, db=0, decode_responses=True)
print(r.ping())  # 返回 True 说明连通
