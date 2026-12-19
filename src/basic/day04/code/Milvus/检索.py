import json
import random
import re
from collections import Counter
from pymilvus import AnnSearchRequest, DataType, MilvusClient, RRFRanker, WeightedRanker

# 1. 连接 Milvus 客户端并切换数据库
client = MilvusClient(uri="http://localhost:19530", token="root:Milvus")
databases = client.list_databases()

if "milvus_demo" not in databases:
    client.create_database(db_name="milvus_demo")
client.use_database(db_name="milvus_demo")


def demo_exp():
    COLLECTION_NAME = "my_collection"
    if client.has_collection(COLLECTION_NAME):
        client.drop_collection(COLLECTION_NAME)

    # 2. 定义 Schema（Milvus v2.4.10 支持 SPARSE_FLOAT_VECTOR，但不支持 v2.5+ 的内置 BM25 Function）
    schema = client.create_schema(auto_id=False)

    schema.add_field(
        field_name="id",
        datatype=DataType.INT64,
        is_primary=True,
        description="product id",
    )
    schema.add_field(
        field_name="text",
        datatype=DataType.VARCHAR,
        max_length=1000,
        description="raw text of product description",
    )
    schema.add_field(
        field_name="text_dense",
        datatype=DataType.FLOAT_VECTOR,
        dim=768,
        description="text dense embedding",
    )
    schema.add_field(
        field_name="text_sparse",
        datatype=DataType.SPARSE_FLOAT_VECTOR,
        description="text sparse embedding generated on client side for Milvus 2.4",
    )
    schema.add_field(
        field_name="image_dense",
        datatype=DataType.FLOAT_VECTOR,
        dim=512,
        description="image dense embedding",
    )

    # 3. 配置索引（Milvus 2.4 中稀疏向量需使用 SPARSE_INVERTED_INDEX + IP）
    index_params = client.prepare_index_params()

    index_params.add_index(
        field_name="text_dense",
        index_name="text_dense_index",
        index_type="AUTOINDEX",
        metric_type="IP",
    )
    index_params.add_index(
        field_name="text_sparse",
        index_name="text_sparse_index",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="IP",
    )
    index_params.add_index(
        field_name="image_dense",
        index_name="image_dense_index",
        index_type="AUTOINDEX",
        metric_type="IP",
    )

    # 创建集合并自动建索引、加载（Strong 一致性确保写入后立刻可检索）
    client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=schema,
        index_params=index_params,
        consistency_level="Strong",
    )

    def generate_dense_vector(dim: int) -> list[float]:
        return [random.random() for _ in range(dim)]

    # 客户端简易词频稀疏向量编码器（替代 Milvus 2.5+ 的服务端内置 BM25）
    vocab: dict[str, int] = {}

    def text_to_sparse_vector(text: str) -> dict[int, float]:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        counts = Counter(tokens)
        sparse_vec: dict[int, float] = {}
        for token, count in counts.items():
            token_id = vocab.setdefault(token, len(vocab) + 1)
            sparse_vec[token_id] = float(count)
        return sparse_vec

    # 4. 插入多模态 + 稀疏/稠密数据
    raw_docs = [
        (0, "Red cotton t-shirt with round neck"),
        (1, "Wireless noise-cancelling over-ear headphones"),
        (2, "Stainless steel water bottle, 500ml"),
    ]

    data = [
        {
            "id": doc_id,
            "text": text,
            "text_dense": generate_dense_vector(768),
            "text_sparse": text_to_sparse_vector(text),
            "image_dense": generate_dense_vector(512),
        }
        for doc_id, text in raw_docs
    ]

    res = client.insert(collection_name=COLLECTION_NAME, data=data)
    print("Insert result:", res)

    # 5. 三路混合检索（稠密文本 + 稀疏关键词 + 图像向量）
    query_text = "white headphones, quiet and comfortable"
    query_dense_vector = generate_dense_vector(768)
    query_sparse_vector = text_to_sparse_vector(query_text)
    query_multimodal_vector = generate_dense_vector(512)

    # text semantic search (dense)
    request_1 = AnnSearchRequest(
        data=[query_dense_vector],
        anns_field="text_dense",
        param={"metric_type": "IP"},
        limit=2,
    )

    # full-text / keyword search (sparse)
    request_2 = AnnSearchRequest(
        data=[query_sparse_vector],
        anns_field="text_sparse",
        param={"metric_type": "IP"},
        limit=2,
    )

    # text-to-image search (multimodal)
    request_3 = AnnSearchRequest(
        data=[query_multimodal_vector],
        anns_field="image_dense",
        param={"metric_type": "IP"},
        limit=2,
    )

    reqs = [request_1, request_2, request_3]

    # pymilvus 2.5.4 + Milvus 2.4 使用 RRFRanker 替代 v2.5.11+ 的 FunctionType.RERANK
    ranker = RRFRanker(k=100)

    res = client.hybrid_search(
        collection_name=COLLECTION_NAME,
        reqs=reqs,
        ranker=ranker,
        limit=2,
        output_fields=["id", "text"],
    )

    for hits in res:
        print("TopK results:")
        for hit in hits:
            print(hit)


# entity实体数据的操作：查询
def query_operation():
    # # todo: 1. 单向量搜索
    res = client.search(
        collection_name="demo_v2",
        data=[
            [
                0.19886812562848388,
                0.06023560599112088,
                0.6976963061752597,
                0.2614474506242501,
                0.838729485096104,
            ]
        ],
        limit=2,
        search_params={"metric_type": "IP"},
        output_fields=["id", "vector"],
    )  # search_params是在查询时执行距离计算方式，如果定义索引的时候，已经制定了方式可以不写
    print(res)

    # todo: 2. 批量向量搜索
    res = client.search(
        collection_name="demo_v2",
        data=[
            [
                0.19886812562848388,
                0.06023560599112088,
                0.6976963061752597,
                0.2614474506242501,
                0.838729485096104,
            ],
            [
                0.3172005263489739,
                0.9719044792798428,
                -0.36981146090600725,
                -0.4860894583077995,
                0.95791889146345,
            ],
        ],
        limit=2,
        search_params={"metric_type": "IP"},
        output_fields=["id", "vector"],
    )  # search_params是在查询时执行距离计算方式，如果定义索引的时候，已经制定了方式可以不写
    print(res)

    # todo: 3. 分区搜索
    # 要进行分区搜索，只需在搜索请求的 partition_names 中包含目标分区的名称即可。这指定search操作仅考虑指定分区内的向量。
    res = client.search(
        collection_name="demo_v2",
        data=[
            [
                0.02174828545444263,
                0.058611125483182924,
                0.6168633415965343,
                -0.7944160935612321,
                0.5554828317581426,
            ]
        ],
        limit=5,
        search_params={"metric_type": "IP", "params": {}},
        partition_names=["partitionA"],  # 这里指定搜索的分区
    )
    print(res)

    # todo: 4.使用输出字段进行搜索
    # 使用输出字段进行搜索允许您指定搜索结果中应包含匹配向量的哪些属性或字段。
    res = client.search(
        collection_name="demo_v2",
        data=[
            [
                0.3580376395471989,
                -0.6023495712049978,
                0.18414012509913835,
                -0.26286205330961354,
                0.9029438446296592,
            ]
        ],
        limit=5,
        search_params={"metric_type": "IP", "params": {}},
        output_fields=["vector", "color"],  # 返回定义的字段
    )
    print(res)

    # todo: 5.过滤搜索
    # 过滤器搜索：筛选搜索将标量筛选器应用于矢量搜索，允许我们根据特定条件优化搜索结果。
    # 例如，要根据字符串模式优化搜索结果，可以使用 like 运算符。此运算符通过考虑前缀、中缀和后缀来启用字符串匹配：
    # 筛选颜色以红色为前缀的结果：
    res = client.search(
        collection_name="demo_v2",
        data=[
            [
                0.3580376395471989,
                -0.6023495712049978,
                0.18414012509913835,
                -0.26286205330961354,
                0.9029438446296592,
            ]
        ],
        limit=5,
        search_params={"metric_type": "IP", "params": {}},
        output_fields=["color"],
        filter='color like "red%"',
    )
    print(res)

    # todo: 6.范围搜索
    # 范围搜索允许查找距查询向量指定距离范围内的向量。
    # 范围搜索:radius：定义搜索空间的外边界。只有距查询向量在此距离内的向量才被视为潜在匹配。
    # range_filter：虽然radius设置搜索的外部限制，但可以选择使用range_filter来定义内部边界，创建一个距离范围，在该范围内向量必须落下才被视为匹配。
    search_params = {
        "metric_type": "IP",
        "params": {
            "radius": 0.8,  # 搜索圆的半径
            "range_filter": 1,  # 范围过滤器，用于过滤出不在搜索圆内的向量。
        },
    }

    res = client.search(
        collection_name="demo_v2",
        data=[
            [
                0.3580376395471989,
                -0.6023495712049978,
                0.18414012509913835,
                -0.26286205330961354,
                0.9029438446296592,
            ]
        ],
        limit=3,  # 返回的搜索结果最大数量
        search_params=search_params,
        output_fields=["color"],
    )
    #
    #
    print(res)
    result = json.dumps(res, indent=4)
    print(result)


# 复杂查询
def complex_query():
    COLLECTION_NAME = "demo_v3"
    if client.has_collection(COLLECTION_NAME):
        client.drop_collection(COLLECTION_NAME)

    # # 定义schema

    schema = client.create_schema(enable_dynamic_field=False)

    schema.add_field(field_name="film_id", datatype=DataType.INT64, is_primary=True)
    schema.add_field(
        field_name="filmVector", datatype=DataType.FLOAT_VECTOR, dim=5
    )  # 向量字段
    schema.add_field(
        field_name="posterVector", datatype=DataType.FLOAT_VECTOR, dim=5
    )  # 向量字段
    # #
    # 定义索引
    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="filmVector",
        index_type="IVF_FLAT",
        metric_type="L2",
        params={"nlist": 128},
    )
    index_params.add_index(
        field_name="posterVector", index_type="AUTOINDEX", metric_type="COSINE"
    )

    # 创建集合
    client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=schema,
        index_params=index_params,
        consistency_level="Strong",
    )

    # 向量库中插入实体
    entities = []
    for film_id in range(1, 1001):
        # 构造实体
        film_vector = [random.random() for _ in range(5)]
        poster_vector = [random.random() for _ in range(5)]
        entity = {
            "film_id": film_id,
            "filmVector": film_vector,
            "posterVector": poster_vector,
        }
        entities.append(entity)

    client.insert(collection_name=COLLECTION_NAME, data=entities)
    # ---------------------------------------------------------------------------------
    # 多向量查询（注意和批量向量查询不同）
    # 多向量搜索使用 hybrid_search() API 在一次调用中执行多个 ANN 搜索请求。每个 AnnSearchRequest 代表特定矢量场上的单个搜索请求。
    # 示例创建两个 AnnSearchRequest 实例以对两个向量字段执行单独的相似性搜索。
    # 创建多搜索请求 filmVector
    # ---------------------------------------------------------------------------------
    query_filmVector = [
        [
            0.8896863042430693,
            0.370613100114602,
            0.23779315077113428,
            0.38227915951132996,
            0.5997064603128835,
        ]
    ]
    request_1 = AnnSearchRequest(
        data=query_filmVector,
        anns_field="filmVector",  # 该参数值必须与集合模式中使用的值相同。
        param={
            "metric_type": "L2",  # 搜索距离方式=>欧式距离
            "params": {"nprobe": 10},  # 查询前10个最相似的簇
        },  # nprobe代表访问簇的数量
        limit=2,
    )

    # 创建多搜索请求 posterVector
    query_posterVector = [
        [
            0.02550758562349764,
            0.006085637357292062,
            0.5325251250159071,
            0.7676432650114147,
            0.5521074424751443,
        ]
    ]

    request_2 = AnnSearchRequest(
        data=query_posterVector,
        anns_field="posterVector",
        # 该参数值必须与集合模式中使用的值相同。
        param={"metric_type": "COSINE"},  # 搜索距离方式=>余弦相似度
        limit=2,
    )

    reqs = [request_1, request_2]

    ranker = RRFRanker(60)  # RRFRanker倒数融合排序
    # ranker = WeightedRanker(0.7, 0.3)  # 自定义权重融合

    res = client.hybrid_search(
        collection_name=COLLECTION_NAME,
        reqs=reqs,
        ranker=ranker,
        limit=2,
        output_fields=["filmVector", "posterVector"],
    )
    for hits in res:
        print("TopK results:")
        for hit in hits:
            print(hit)


complex_query()
