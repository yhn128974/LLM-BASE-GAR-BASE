from pymilvus import MilvusClient

# 链数据库客户端
client = MilvusClient(uri="http://localhost:19530", token="root:Milvus")


existing_dbs = client.list_databases()

# 创建数据库
if "my_database_1" not in existing_dbs:
    client.create_database(db_name="my_database_1")

if "my_database_2" not in existing_dbs:
    client.create_database(
        db_name="my_database_2", properties={"database.replica.number": 3}
    )

# List all existing databases
print(client.list_databases())
# # ['default', 'my_database_1', 'my_database_2']

# 查看数据库属性
print(client.describe_database(db_name="default"))

# 修改数据库属性
if "my_database_1" not in existing_dbs:
    client.alter_database_properties(
        db_name="my_database_1", properties={"database.max.collections": 10}
    )

    # 删除数据库属性
    client.drop_database_properties(
        db_name="my_database_1", property_keys=["database.max.collections"]
    )

# 删除数据库
if "my_database_2" in existing_dbs:
    client.drop_database(db_name="my_database_2")


print(client.list_databases())
