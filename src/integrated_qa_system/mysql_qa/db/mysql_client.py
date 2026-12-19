import sys
from pathlib import Path

# 导入 MySQL 连接库
import pymysql

# 导入pandas
import pandas as pd

# 将 integrated_qa_system 目录加入模块搜索路径
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 导入配置和日志
from base import  logger,Config
config = Config()

class MySQLClient:
    """MySQL 数据库客户端，封装连接管理、建表、CSV 批量导入以及问答数据查询等操作。"""
    def __init__(self):
        """初始化 MySQL 数据库连接与游标。

        从全局配置 ``config`` 读取主机、端口、账号、密码和数据库名，
        使用 ``utf8mb4`` 字符集建立连接并创建游标。

        Raises:
            pymysql.MySQLError: 当数据库连接失败时抛出。
        """
        # 初始化日志
        self.logger = logger

        try:
            # 连接 MySQL 数据库
            self.connection = pymysql.connect(
                host=config.MYSQL_HOST,
                port=config.MYSQL_PORT,
                user=config.MYSQL_USER,
                password=config.MYSQL_PASSWORD,
                database=config.MYSQL_DATABASE,
                charset="utf8mb4",
            )
            # 创建游标
            self.cursor = self.connection.cursor()
            # 记录连接成功
            self.logger.info("MySQL 连接成功")
        except pymysql.MySQLError as e:
            # 记录连接失败
            self.logger.error(f"MySQL 连接失败: {e}")
            raise

    def create_table(self):
        """创建学科知识问答表 ``jpkb``（若不存在）。

        表字段包括自增主键 ``ID``、学科名称 ``SUBJECT_NAME``、
        问题 ``QUESTION_NAME`` 以及答案 ``ANSWER``。

        Raises:
            pymysql.MySQLError: 当建表 SQL 执行失败时抛出。
        """
        create_table_query = """ 
                            CREATE TABLE IF NOT EXISTS jpkb
                            (
                             ID INT AUTO_INCREMENT PRIMARY KEY,
                                SUBJECT_NAME VARCHAR(20),
                                QUESTION_NAME VARCHAR(100),
                                ANSWER VARCHAR(1000)
                            )
                             """
        try:
            self.cursor.execute(create_table_query)
            self.connection.commit()
            self.logger.info("表创建成功")
        except pymysql.MySQLError as e:
            self.logger.error(f"表创建失败: {e}")
            raise

    def insert_data(self, csv_path):
        """读取 CSV 文件并将问答数据批量插入 ``jpkb`` 表。

        CSV 文件需包含 ``学科名称``、``问题`` 和 ``答案`` 三列。
        若文件不存在或为空，将记录警告日志并直接跳过。
        插入过程中出现异常会自动回滚事务。

        Args:
            csv_path (str | Path): CSV 数据文件的路径。

        Raises:
            Exception: 当读取文件或执行插入 SQL 失败时抛出（已先执行回滚）。
        """
        csv_file = Path(csv_path)
        if not csv_file.exists() or csv_file.stat().st_size == 0:
            self.logger.warning(f"CSV 文件不存在或为空，跳过插入: {csv_file}")
            return
        try:
            data = pd.read_csv(csv_file)
            for _, row in data.iterrows():
                insert_query = "INSERT INTO jpkb (subject_name, question, answer) VALUES (%s, %s, %s)"
                self.cursor.execute(
                    insert_query, (row["学科名称"], row["问题"], row["答案"])
                )
            self.connection.commit()
            self.logger.info("数据插入成功")
        except Exception as e:
            self.logger.error(f"数据插入失败: {e}")
            self.connection.rollback()
            raise

    def fetch_questions(self):
        """查询 ``jpkb`` 表中的所有问题。

        Returns:
            tuple | list: 查询成功返回包含问题记录的元组（每项为单元素元组）；
            查询失败时记录错误日志并返回空列表。
        """
        # 获取所有问题
        try:
            # 执行查询
            self.cursor.execute("SELECT question FROM jpkb")
            # 获取结果
            results = self.cursor.fetchall()
            # 记录获取成功
            self.logger.info("成功获取问题")
            # 返回结果
            return results
        except pymysql.MySQLError as e:
            # 记录查询失败
            self.logger.error(f"查询失败: {e}")
            # 返回空列表
            return []

    def fetch_answer(self, question):
        """根据问题文本精确查询对应的答案。

        Args:
            question (str): 需要查询的问题内容。

        Returns:
            str | None: 找到匹配记录时返回答案字符串，未找到或查询出错时返回 ``None``。
        """
        # 获取指定问题的答案
        try:
            # 执行查询
            self.cursor.execute(
                "SELECT answer FROM jpkb WHERE question=%s", (question,)
            )
            # 获取结果
            result = self.cursor.fetchone()
            # 返回答案或 None
            return result[0] if result else None
        except pymysql.MySQLError as e:
            # 记录答案获取失败
            self.logger.error(f"答案获取失败: {e}")
            # 返回 None
            return None

    def close(self):
        """安全关闭 MySQL 数据库连接，并在关闭失败时记录错误日志。"""
        # 关闭数据库连接
        try:
            # 关闭连接
            self.connection.close()
            # 记录关闭成功
            self.logger.info("MySQL 连接已关闭")
        except pymysql.MySQLError as e:
            # 记录关闭失败
            self.logger.error(f"关闭连接失败: {e}")


if __name__ == "__main__":
    # todo 必须先创建库：语句如下：
    # create database if not exists subjects_kg charset utf8;
    csv_path = Path(__file__).resolve().parents[1] / "data" / "JP学科知识问答.csv"
    mysql_client = MySQLClient()
    try:
        mysql_client.create_table()
        mysql_client.insert_data(csv_path)
    finally:
        mysql_client.close()
