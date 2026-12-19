from pymilvus import MilvusClient, DataType

# 链数据库客户端
client = MilvusClient(uri="http://localhost:19530", token="root:Milvus")
databases = client.list_databases()


if "milvus_demo" not in databases:
    client.create_database(db_name="milvus_demo")
else:
    # client.using_database(db_name="milvus_demo")
    client.use_database(db_name="milvus_demo")

schema = MilvusClient.create_schema()


schema.add_field(
    field_name="my_id",
    datatype=DataType.INT64,
    is_primary=True,
    auto_id=False,
)
schema.add_field(field_name="my_vector", datatype=DataType.FLOAT_VECTOR, dim=5)

schema.add_field(field_name="my_varchar", datatype=DataType.VARCHAR, max_length=512)

schema.add_field(
    field_name="my_array",
    datatype=DataType.ARRAY,
    element_type=DataType.VARCHAR,
    max_capacity=5,
    max_length=512,
)

# 不能像sql一样直接给表添加字段，只能创建一样新表或者直接覆盖更新表的参数
current_collection = client.create_collection("collectiondemov3", schema=schema)
print("表创建成功")
