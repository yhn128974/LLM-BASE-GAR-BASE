from pymilvus import MilvusClient, DataType

# 链数据库客户端
client = MilvusClient(uri="http://localhost:19530", token="root:Milvus")
databases = client.list_databases()


if "milvus_demo" not in databases:
    client.create_database(db_name="milvus_demo")
else:
    # client.using_database(db_name="milvus_demo")
    client.use_database(db_name="milvus_demo")


# 对象初始化
index_params = client.prepare_index_params()

# 设置索引
index_params.add_index(
    field_name="my_vector",
    metric_type="COSINE",
    index_type="",
    index_name="vector_index",
)
# 给具体表添加索引
client.create_index(collection_name="collectiondemov3", index_params=index_params)

res = client.list_indexes(collection_name="collectiondemov3")
print("索引列表", res)


res = client.describe_index(
    collection_name="collectiondemov3", index_name="vector_index"
)
print("索引表述信息", res)

print(client.get_load_state(collection_name="collectiondemov3"))
