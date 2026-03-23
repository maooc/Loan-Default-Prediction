"""
贷款违约预测模型 - 重构版

基于 Pandas 和 Scikit-learn 的机器学习代码，使用 Pipeline 进行特征工程。

优化点：
1. 使用 sklearn.compose.ColumnTransformer 构建特征工程 Pipeline
2. 封装自定义 Transformer 处理文本替换和标签映射
3. 升级 sklearn API 到最新版本
4. 使用 sklearn.metrics 原生函数评估模型
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split, cross_val_predict, KFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
import warnings

warnings.filterwarnings('ignore')


# =============================================================================
# 自定义 Transformer 类
# =============================================================================

class PercentageCleaner(BaseEstimator, TransformerMixin):
    """
    清理百分比字符串，移除百分号并转换为浮点数。

    例如："10.65%" -> 10.65
    """

    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in X.columns:
            X[col] = X[col].astype(str).str.rstrip('%').astype(float)
        return X


class EmploymentLengthMapper(BaseEstimator, TransformerMixin):
    """
    将就业年限文本映射为数值。

    例如："10+ years" -> 10, "< 1 year" -> 0
    """

    def __init__(self):
        self.mapping = {
            "10+ years": 10,
            "9 years": 9,
            "8 years": 8,
            "7 years": 7,
            "6 years": 6,
            "5 years": 5,
            "4 years": 4,
            "3 years": 3,
            "2 years": 2,
            "1 year": 1,
            "< 1 year": 0,
            "n/a": 0
        }

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in X.columns:
            X[col] = X[col].map(self.mapping).fillna(0)
        return X


class LoanStatusMapper(BaseEstimator, TransformerMixin):
    """
    将贷款状态映射为二分类目标变量。

    Fully Paid -> 1 (正常还款)
    Charged Off -> 0 (违约)
    其他状态根据业务规则映射
    """

    def __init__(self):
        self.mapping = {
            'Fully Paid': 1,
            'Does not meet the credit policy. Status:Fully Paid': 1,
            'Current': 1,
            'Charged Off': 0,
            'Does not meet the credit policy. Status:Charged Off': 0,
            'Late (31-120 days)': 0,
            'Late (16-30 days)': 0,
            'In Grace Period': 0,
            'Default': 0
        }

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in X.columns:
            X[col] = X[col].map(self.mapping)
        return X


class ColumnDropper(BaseEstimator, TransformerMixin):
    """
    删除指定列。
    """

    def __init__(self, columns_to_drop):
        self.columns_to_drop = columns_to_drop

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=self.columns_to_drop, errors='ignore')


# =============================================================================
# 数据加载和预处理函数
# =============================================================================

def load_data(filepath):
    """
    加载贷款数据，支持直接读取 CSV 或 ZIP 压缩文件。

    Args:
        filepath: CSV 文件路径或 ZIP 文件路径

    Returns:
        pd.DataFrame: 原始数据
    """
    try:
        if filepath.endswith('.zip'):
            data = pd.read_csv(filepath, low_memory=False, skiprows=1, compression='zip')
        else:
            data = pd.read_csv(filepath, low_memory=False, skiprows=1)
        print(f"数据集加载成功: {data.shape[0]} 行, {data.shape[1]} 列")
        return data
    except FileNotFoundError:
        # 尝试查找 ZIP 文件
        zip_path = filepath.replace('.csv', '.csv.zip')
        try:
            data = pd.read_csv(zip_path, low_memory=False, skiprows=1, compression='zip')
            print(f"数据集加载成功 (从 ZIP): {data.shape[0]} 行, {data.shape[1]} 列")
            return data
        except FileNotFoundError:
            print(f"数据加载失败: 找不到文件 {filepath} 或 {zip_path}")
            raise
    except Exception as e:
        print(f"数据加载失败: {e}")
        raise


def get_columns_to_drop():
    """
    获取需要删除的列列表。

    这些列包含未来信息、无关信息或冗余信息。

    Returns:
        list: 需要删除的列名列表
    """
    columns_to_drop = [
        # 第一组：ID 和无关列
        'id', 'member_id', 'funded_amnt', 'funded_amnt_inv',
        'grade', 'sub_grade', 'emp_title', 'desc', 'url',

        # 第二组：时间相关（泄露未来信息）
        'issue_d', 'zip_code',

        # 第三组：还款进度相关（泄露未来信息）
        'out_prncp', 'out_prncp_inv', 'total_pymnt', 'total_pymnt_inv',
        'total_rec_prncp', 'total_rec_int', 'total_rec_late_fee',

        # 第四组：催收和违约相关（泄露未来信息）
        'recoveries', 'collection_recovery_fee', 'last_pymnt_d', 'last_pymnt_amnt',

        # 其他不需要的列
        'last_credit_pull_d', 'earliest_cr_line', 'addr_state', 'title',
        'collections_12_mths_ex_med', 'policy_code', 'application_type',
        'acc_now_delinq', 'chargeoff_within_12_mths', 'delinq_amnt', 'tax_liens'
    ]
    return columns_to_drop


def get_feature_columns():
    """
    获取特征列分类。

    Returns:
        tuple: (数值列, 百分比列, 就业年限列, 分类列, 目标列)
    """
    numeric_columns = [
        'loan_amnt', 'installment', 'annual_inc', 'dti',
        'delinq_2yrs', 'inq_last_6mths', 'open_acc', 'pub_rec',
        'revol_bal', 'total_acc', 'pub_rec_bankruptcies'
    ]

    percentage_columns = ['int_rate', 'revol_util']

    employment_columns = ['emp_length']

    categorical_columns = [
        'home_ownership', 'verification_status', 'purpose', 'term'
    ]

    target_column = ['loan_status']

    return numeric_columns, percentage_columns, employment_columns, categorical_columns, target_column


# =============================================================================
# Pipeline 构建函数
# =============================================================================

def create_preprocessing_pipeline(
    numeric_columns, percentage_columns, employment_columns, categorical_columns
):
    """
    创建数据预处理 Pipeline。

    Args:
        numeric_columns: 数值列列表
        percentage_columns: 百分比列列表
        employment_columns: 就业年限列列表
        categorical_columns: 分类列列表

    Returns:
        ColumnTransformer: 预处理管道
    """
    # 数值特征处理：填充缺失值 + 标准化
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # 百分比特征处理：清理百分号 + 填充缺失值 + 标准化
    percentage_transformer = Pipeline(steps=[
        ('cleaner', PercentageCleaner()),
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # 就业年限特征处理：映射 + 填充缺失值 + 标准化
    employment_transformer = Pipeline(steps=[
        ('mapper', EmploymentLengthMapper()),
        ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
        ('scaler', StandardScaler())
    ])

    # 分类特征处理：填充缺失值 + One-Hot 编码
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    # 组合所有特征处理
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_columns),
            ('pct', percentage_transformer, percentage_columns),
            ('emp', employment_transformer, employment_columns),
            ('cat', categorical_transformer, categorical_columns)
        ],
        remainder='drop'  # 删除未指定的列
    )

    return preprocessor


def create_feature_pipeline(
    numeric_columns, percentage_columns, employment_columns, categorical_columns
):
    """
    创建完整的特征工程 Pipeline，包含方差阈值过滤。

    Args:
        numeric_columns: 数值列列表
        percentage_columns: 百分比列列表
        employment_columns: 就业年限列列表
        categorical_columns: 分类列列表

    Returns:
        Pipeline: 完整的特征工程管道
    """
    preprocessor = create_preprocessing_pipeline(
        numeric_columns, percentage_columns, employment_columns, categorical_columns
    )

    # 完整 Pipeline：预处理 + 方差阈值过滤
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('variance_threshold', VarianceThreshold(threshold=0.0))
    ])

    return pipeline


# =============================================================================
# 模型评估函数
# =============================================================================

def evaluate_model(y_true, y_pred, model_name="Model"):
    """
    评估模型性能，使用 sklearn.metrics 原生函数。

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        model_name: 模型名称（用于输出）

    Returns:
        dict: 包含各项评估指标的字典
    """
    # 计算混淆矩阵
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    # 计算各项指标
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0),
        'true_positive_rate': tp / (tp + fn) if (tp + fn) > 0 else 0,
        'false_positive_rate': fp / (fp + tn) if (fp + tn) > 0 else 0,
        'true_positive': tp,
        'false_positive': fp,
        'true_negative': tn,
        'false_negative': fn
    }

    # 打印评估结果
    print(f"\n{'='*50}")
    print(f"模型评估结果: {model_name}")
    print(f"{'='*50}")
    print(f"准确率 (Accuracy): {metrics['accuracy']:.4f}")
    print(f"精确率 (Precision): {metrics['precision']:.4f}")
    print(f"召回率 (Recall): {metrics['recall']:.4f}")
    print(f"F1 分数: {metrics['f1_score']:.4f}")
    print(f"真正例率 (TPR): {metrics['true_positive_rate']:.4f}")
    print(f"假正例率 (FPR): {metrics['false_positive_rate']:.4f}")
    print(f"\n混淆矩阵:")
    print(f"  真正例 (TP): {tp}")
    print(f"  假正例 (FP): {fp}")
    print(f"  真负例 (TN): {tn}")
    print(f"  假负例 (FN): {fn}")
    print(f"{'='*50}\n")

    return metrics


def cross_validate_model(model, X, y, cv=5, model_name="Model"):
    """
    使用交叉验证评估模型。

    Args:
        model: 模型实例
        X: 特征矩阵
        y: 目标变量
        cv: 交叉验证折数
        model_name: 模型名称

    Returns:
        dict: 交叉验证评估指标
    """
    kf = KFold(n_splits=cv, shuffle=True, random_state=42)
    predictions = cross_val_predict(model, X, y, cv=kf)

    metrics = evaluate_model(y, predictions, f"{model_name} (Cross-Validation)")

    return metrics


# =============================================================================
# 主流程函数
# =============================================================================

def prepare_data(data):
    """
    准备数据：删除不需要的列，处理目标变量。

    Args:
        data: 原始数据 DataFrame

    Returns:
        tuple: (特征 DataFrame, 目标 Series)
    """
    # 删除不需要的列
    columns_to_drop = get_columns_to_drop()
    data = data.drop(columns=columns_to_drop, errors='ignore')

    # 处理目标变量
    target_mapper = LoanStatusMapper()
    data['loan_status'] = target_mapper.fit_transform(data[['loan_status']])

    # 删除目标变量为 NaN 的行
    data = data.dropna(subset=['loan_status'])

    # 分离特征和目标
    X = data.drop(columns=['loan_status'])
    y = data['loan_status'].astype(int)

    return X, y


def train_and_evaluate(X, y, test_size=0.2):
    """
    训练并评估多个模型。

    Args:
        X: 特征 DataFrame
        y: 目标 Series
        test_size: 测试集比例
    """
    # 获取特征列分类
    numeric_columns, percentage_columns, employment_columns, categorical_columns, _ = get_feature_columns()

    # 创建特征工程 Pipeline
    feature_pipeline = create_feature_pipeline(
        numeric_columns, percentage_columns, employment_columns, categorical_columns
    )

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    print(f"训练集大小: {len(X_train)}")
    print(f"测试集大小: {len(X_test)}")

    # 拟合特征工程 Pipeline 并转换数据
    print("\n正在进行特征工程...")
    X_train_transformed = feature_pipeline.fit_transform(X_train)
    X_test_transformed = feature_pipeline.transform(X_test)

    print(f"特征工程后特征数量: {X_train_transformed.shape[1]}")

    # 定义要评估的模型
    models = [
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
        ("Logistic Regression (Balanced)", LogisticRegression(
            max_iter=1000, class_weight='balanced', random_state=42)),
        ("Random Forest", RandomForestClassifier(
            n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1))
    ]

    # 训练和评估每个模型
    results = {}
    for model_name, model in models:
        print(f"\n正在训练: {model_name}...")

        # 训练模型
        model.fit(X_train_transformed, y_train)

        # 在测试集上预测
        y_pred = model.predict(X_test_transformed)

        # 评估模型
        metrics = evaluate_model(y_test, y_pred, model_name)
        results[model_name] = metrics

        # 交叉验证
        print(f"\n进行交叉验证...")
        cross_validate_model(model, X_train_transformed, y_train, cv=5, model_name=model_name)

    return results, feature_pipeline


def predict_new_data(new_data, feature_pipeline, model):
    """
    使用训练好的 Pipeline 和模型对新数据进行预测。

    Args:
        new_data: 新数据 DataFrame
        feature_pipeline: 训练好的特征工程 Pipeline
        model: 训练好的模型

    Returns:
        np.array: 预测结果
    """
    X_transformed = feature_pipeline.transform(new_data)
    predictions = model.predict(X_transformed)
    return predictions


# =============================================================================
# 主入口
# =============================================================================

def main():
    """
    主函数：加载数据、预处理、训练模型、评估性能。
    """
    # 数据文件路径
    data_path = "LoanStats3a.csv"

    # 加载数据
    print("="*50)
    print("贷款违约预测模型")
    print("="*50)
    print(f"\n正在加载数据: {data_path}")
    raw_data = load_data(data_path)

    # 数据探索
    print(f"\n数据预览:")
    print(raw_data.head())
    print(f"\n目标变量分布:")
    print(raw_data['loan_status'].value_counts())

    # 准备数据
    print("\n正在准备数据...")
    X, y = prepare_data(raw_data)

    print(f"\n特征矩阵形状: {X.shape}")
    print(f"目标变量形状: {y.shape}")
    print(f"\n目标变量分布:")
    print(y.value_counts())

    # 训练和评估模型
    results, feature_pipeline = train_and_evaluate(X, y, test_size=0.2)

    print("\n" + "="*50)
    print("所有模型评估完成!")
    print("="*50)

    return results, feature_pipeline


if __name__ == '__main__':
    main()
