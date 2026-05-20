import streamlit as st
import pandas as pd
import joblib
import os
from datetime import datetime
import numpy as np
import xgboost as xgb

# -------------------------- 页面基础配置 + 敖丙背景（修复显示问题） --------------------------
st.set_page_config(
    page_title="抗菌肽检测系统",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS：增强版背景美化 + 动态效果
st.markdown("""
    <style>
    /* 基础布局设置 */
    .stApp {
        position: relative;
        min-height: 100vh;
        background: linear-gradient(135deg, #f5f7fa 0%, #e4f2f7 50%, #d4e9f2 100%);
    }

    /* 动态背景图层 - 使用CSS动画增强视觉效果 */
    .stApp::before {
        content: "";
        position: fixed;
        top: 0;
        left: 0;
        width: 200%;
        height: 200%;
        background: 
            url("https://pic1.zhimg.com/v2-8c897810688699299988668877699889_r.jpg?source=1940ef5c") center/cover no-repeat,
            radial-gradient(circle at 50% 50%, rgba(142, 197, 252, 0.1) 0%, rgba(224, 242, 254, 0.3) 100%);
        background-blend-mode: overlay;
        opacity: 0.12;
        z-index: -1;
        animation: bgMove 60s linear infinite;
        pointer-events: none;
    }

    /* 背景移动动画 */
    @keyframes bgMove {
        0% { transform: translate(0, 0) scale(1); }
        50% { transform: translate(-10%, -5%) scale(1.05); }
        100% { transform: translate(0, 0) scale(1); }
    }

    /* 内容容器增强 - 毛玻璃效果 */
    [data-testid="stMainContent"],
    [data-testid="stSidebar"] {
        background: rgba(255, 255, 255, 0.92) !important;
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        border-radius: 12px;
        box-shadow: 
            0 8px 32px 0 rgba(31, 38, 135, 0.07),
            0 0 0 1px rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.3);
    }

    /* 侧边栏特别样式 */
    [data-testid="stSidebar"] {
        margin: 12px 0 12px 12px;
        background: linear-gradient(to bottom, rgba(255,255,255,0.95), rgba(245,247,250,0.95)) !important;
    }

    /* 标题和文本优化 */
    .stTitle, .stSubheader, .stText {
        color: #2c3e50 !important;
        font-weight: 600 !important;
        letter-spacing: 0.2px;
    }

    /* 按钮和交互元素 */
    .stButton>button {
        background: linear-gradient(135deg, #6e8efb, #a777e3) !important;
        color: white !important;
        border: none !important;
        box-shadow: 0 4px 12px rgba(110, 142, 251, 0.3);
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(110, 142, 251, 0.4);
    }

    /* 数据框样式 */
    [data-testid="stDataFrame"] {
        border-radius: 10px !important;
        overflow: hidden !important;
        box-shadow: 0 4px 8px rgba(0,0,0,0.05) !important;
        border: 1px solid #e0e6ed !important;
    }

    /* 指标卡片 */
    .stMetric>div {
        background: white !important;
        border-radius: 10px !important;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05) !important;
        border: 1px solid #e0e6ed !important;
    }

    /* 分割线美化 */
    hr {
        border-top: 1px solid #e0e6ed !important;
        margin: 1.5rem 0 !important;
    }

    /* 滚动条美化 */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #f1f1f1;
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb {
        background: #c5c5c5;
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #a8a8a8;
    }
    </style>
    """, unsafe_allow_html=True)
# -------------------------- 全局配置与工具函数 --------------------------
MODEL_CONFIG = {
    "样本有效性校验模型": {
        "path": r"C:\Users\Lenovo\Desktop\AMP\网页搭建\xgb_topk624_model.joblib",
        "desc": "校验上传数据是否为抗菌肽正负样本文件（基础校验）",
        "feature_type": "通用特征（样本有效性校验）"
    },
    "BERT特征二分类模型": {
        "path": r"C:\Users\Lenovo\Desktop\AMP\网页搭建\xgb_grid_best_model.joblib",
        "desc": "基于400维序列特征进行抗菌肽二分类（0=非抗菌肽/1=抗菌肽）",
        "feature_type": "400维序列特征（CTDC_1 ~ CTDC_400）"
    }
}

# 生成768个BERT特征名称
BERT_FEATURES = [f"BERT特征_{i + 1}" for i in range(768)]


# 缓存模型加载
@st.cache_resource(show_spinner="正在加载模型...")
def load_model(model_key):
    try:
        model_path = MODEL_CONFIG[model_key]["path"]
        if not os.path.exists(model_path):
            return None, f"❌ 模型文件不存在：{model_path}"

        loaded_obj = joblib.load(model_path)
        st.write(f"✅ 加载文件类型：{type(loaded_obj)}")

        if isinstance(loaded_obj, dict):
            st.write(f"🔍 字典键列表：{list(loaded_obj.keys())}")
            common_model_keys = ["model", "best_model", "xgb_model", "classifier",
                                 "estimator", "best_estimator", "final_model"]
            target_model = None
            for key in common_model_keys:
                if key in loaded_obj and isinstance(loaded_obj[key], xgb.sklearn.XGBClassifier):
                    target_model = loaded_obj[key]
                    st.success(f"🎉 提取到XGBoost模型（键：{key}）")
                    break
            if target_model is None:
                return None, f"""❌ 字典中未找到XGBoost模型，请补充模型键名后重试"""
            return target_model, "✅ 模型加载成功（从字典提取）"

        elif isinstance(loaded_obj, xgb.sklearn.XGBClassifier):
            st.success("🎉 直接加载到XGBoost模型")
            return loaded_obj, "✅ 模型加载成功"

        else:
            return None, f"❌ 加载的文件不是XGBoost模型（类型：{type(loaded_obj)}）"

    except Exception as e:
        return None, f"❌ 模型加载失败：{str(e)}"


def validate_upload_file(file):
    try:
        if file.name.endswith(".csv"):
            df = pd.read_csv(file)
        elif file.name.endswith(".xlsx"):
            df = pd.read_excel(file)
        else:
            return None, "❌ 仅支持CSV/Excel格式文件"

        if df.empty:
            return None, "❌ 上传文件为空"

        return df, "✅ 文件读取成功"
    except Exception as e:
        return None, f"❌ 文件读取失败：{str(e)}"


def validate_bert_features(df):
    if list(df.columns) != BERT_FEATURES:
        if df.shape[1] == 768:
            df.columns = BERT_FEATURES
            st.warning("⚠️ 文件无表头，已自动命名为CTDC_1 ~ CTDC_400")
        else:
            return None, f"❌ BERT特征维度不匹配（需768列，当前{df.shape[1]}列）"

    if not np.issubdtype(df.values.dtype, np.number):
        return None, "❌ BERT特征需为数值类型（整数/浮点数）"

    if df.isnull().any().any():
        return None, "❌ 特征数据包含缺失值，请清理后重新上传"

    return df, "✅ 768维BERT特征校验通过"


def predict_with_model(model, df, model_key):
    try:
        if "样本有效性校验模型" in model_key:
            validity = model.predict(df)
            df_result = df.copy()
            df_result["样本文件有效性"] = validity
            df_result["有效性说明"] = df_result["样本文件有效性"].map({
                0: "无效样本文件（非抗菌肽正负样本）",
                1: "有效样本文件（抗菌肽正负样本）"
            })
            return df_result, "✅ 样本有效性校验完成"

        elif "BERT特征二分类模型" in model_key:
            pred_label = model.predict(df)
            pred_prob = model.predict_proba(df)[:, 1]
            df_result = df.copy()
            df_result["预测标签"] = pred_label
            df_result["抗菌肽概率"] = pred_prob.round(4)
            df_result["预测结果"] = df_result["预测标签"].map({
                0: "非抗菌肽（0类）",
                1: "抗菌肽（1类）"
            })
            return df_result, "✅ CTDC特征二分类预测完成"
    except Exception as e:
        return None, f"❌ 预测失败：{str(e)}"


def generate_download_files(df, model_key):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_model_name = model_key.replace("（", "_").replace("）", "_").replace("：", "_").replace(" ", "_")

    # Excel格式
    excel_filename = f"抗菌肽预测结果_{clean_model_name}_{timestamp}.xlsx"
    excel_output = pd.ExcelWriter(excel_filename, engine="openpyxl")
    df.to_excel(excel_output, index=False, sheet_name="预测结果")
    excel_output.close()
    with open(excel_filename, "rb") as f:
        excel_data = f.read()
    os.remove(excel_filename)

    # CSV格式
    csv_filename = f"抗菌肽预测结果_{clean_model_name}_{timestamp}.csv"
    df.to_csv(csv_filename, index=False, encoding="utf-8-sig")
    with open(csv_filename, "rb") as f:
        csv_data = f.read()
    os.remove(csv_filename)

    # TXT格式
    txt_filename = f"抗菌肽预测结果_{clean_model_name}_{timestamp}.txt"
    with open(txt_filename, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write(f"抗菌肽检测结果 - 模型：{model_key}\n")
        f.write(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"样本总数：{len(df)}\n")
        f.write("=" * 80 + "\n\n")
        f.write("\t".join(df.columns) + "\n")
        f.write("-" * 80 + "\n")
        for idx, row in df.iterrows():
            row_str = "\t".join([str(val) for val in row.values])
            f.write(row_str + "\n")
    with open(txt_filename, "rb") as f:
        txt_data = f.read()
    os.remove(txt_filename)

    return {
        "excel": (excel_data, excel_filename),
        "csv": (csv_data, csv_filename),
        "txt": (txt_data, txt_filename)
    }


# -------------------------- 侧边栏导航 --------------------------
st.sidebar.title("🧪 抗菌肽检测系统")
st.sidebar.divider()
page = st.sidebar.radio(
    "功能导航",
    ["首页", "数据上传", "模型选择", "结果输出及下载"],
    index=0,
    help="点击切换功能页面"
)

# 初始化session_state
if "uploaded_df" not in st.session_state:
    st.session_state.uploaded_df = None
if "model_key" not in st.session_state:
    st.session_state.model_key = None
if "model" not in st.session_state:
    st.session_state.model = None
if "result_df" not in st.session_state:
    st.session_state.result_df = None
if "predict_msg" not in st.session_state:
    st.session_state.predict_msg = ""

# -------------------------- 页面1：首页 --------------------------
if page == "首页":
    st.title("抗菌肽智能检测系统")
    st.divider()

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.subheader("📋 系统介绍")
        st.write("""
        本系统基于XGBoost算法构建，针对抗菌肽检测提供两大核心功能：
        - **样本有效性校验**：验证上传数据是否为抗菌肽正负样本文件
        - **CTDC特征二分类**：基于400维CTDC文本特征精准判断是否为抗菌肽
        """)

        st.subheader("🔧 使用流程")
        st.write("""
        1. 数据上传：上传包含抗菌肽特征的CSV/Excel文件
        2. 模型选择：根据需求选择校验模型或二分类模型
        3. 结果查看：查看预测结果并下载分析报告（支持Excel/CSV/TXT格式）
        """)

    with col2:
        st.subheader("📌 模型说明")
        for key, config in MODEL_CONFIG.items():
            st.markdown(f"**CTDC特征二分类模型**")
            st.write(f"- 功能：{config['desc']}")
            st.write(f"- 输入特征：{config['feature_type']}")
            st.write(f"- 模型路径：{config['path']}")
            st.divider()


# -------------------------- 页面2：数据上传 --------------------------
elif page == "数据上传":
    st.title("📤 数据上传")
    st.divider()

    uploaded_file = st.file_uploader(
        "请上传检测数据文件",
        type=["csv", "xlsx"],
        help="支持CSV/Excel格式，模型需400列数值特征"
    )

    if uploaded_file:
        df, msg = validate_upload_file(uploaded_file)
        st.info(f"文件信息：{uploaded_file.name}（大小：{uploaded_file.size / 1024:.2f}KB）")
        st.write(msg)

        if df is not None:
            st.subheader("📊 数据预览（前10行）")
            st.dataframe(df.head(10), use_container_width=True)
            st.session_state.uploaded_df = df
            st.success("✅ 数据已保存，可前往「模型选择」页面进行预测")
    else:
        st.session_state.uploaded_df = None
        st.info("💡 请上传CSV/Excel格式的检测数据文件")

# -------------------------- 页面3：模型选择 --------------------------
elif page == "模型选择":
    st.title("🔧 模型选择与预测")
    st.divider()

    if st.session_state.uploaded_df is None:
        st.warning("⚠️ 请先前往「数据上传」页面上传有效数据！")
    else:
        model_key = st.selectbox(
            "选择检测模型",
            list(MODEL_CONFIG.keys()),
            index=0,
            help="根据检测需求选择对应模型"
        )

        st.subheader("📝 模型说明")
        st.write(f"**功能**：{MODEL_CONFIG[model_key]['desc']}")
        st.write(f"**输入特征**：{MODEL_CONFIG[model_key]['feature_type']}")

        df_to_predict = st.session_state.uploaded_df
        if "BERT特征二分类模型" in model_key:
            st.subheader("🔍 BERT特征校验")
            df_valid, bert_msg = validate_bert_features(df_to_predict)
            st.write(bert_msg)
            if df_valid is None:
                st.stop()
            df_to_predict = df_valid

        st.subheader("🔧 模型加载状态")
        model, load_msg = load_model(model_key)
        st.write(load_msg)

        st.session_state.model = model
        st.session_state.model_key = model_key

        if model is not None and st.button("🚀 开始预测", type="primary"):
            with st.spinner("模型正在执行预测..."):
                result_df, pred_msg = predict_with_model(model, df_to_predict, model_key)

            st.subheader("📈 预测结果状态")
            st.write(pred_msg)

            if result_df is not None:
                st.session_state.result_df = result_df
                st.success("✅ 预测完成！可前往「结果输出及下载」页面查看详情")
            else:
                st.session_state.result_df = None
                st.error(pred_msg)

# -------------------------- 页面4：结果输出及下载 --------------------------
elif page == "结果输出及下载":
    st.title("📈 结果输出及下载")
    st.divider()

    if st.session_state.result_df is None:
        st.warning("⚠️ 请先完成「数据上传」和「模型选择」的预测流程！")
    else:
        result_df = st.session_state.result_df
        model_key = st.session_state.model_key

        st.subheader("📊 预测信息汇总")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("使用模型", model_key)
        with col2:
            st.metric("样本总数", len(result_df))
        with col3:
            if "样本有效性校验模型" in model_key:
                valid_count = len(result_df[result_df["样本文件有效性"] == 1])
                st.metric("有效样本文件数", valid_count)
            else:
                positive_count = len(result_df[result_df["预测标签"] == 1])
                st.metric("抗菌肽样本数（1类）", positive_count)

        st.subheader("📋 预测结果详情")
        column_config = {}
        if "样本有效性校验模型" in model_key:
            column_config = {
                "样本文件有效性": st.column_config.NumberColumn("有效性标签（0/1）"),
                "有效性说明": st.column_config.TextColumn("有效性说明", width="medium")
            }
        else:
            column_config = {
                "预测标签": st.column_config.NumberColumn("预测标签（0/1）"),
                "抗菌肽概率": st.column_config.ProgressColumn(
                    "抗菌肽概率",
                    format="%.4f",
                    min_value=0,
                    max_value=1,
                    width="medium"
                ),
                "预测结果": st.column_config.TextColumn("预测结果", width="medium")
            }

        st.dataframe(
            result_df,
            use_container_width=True,
            column_config=column_config,
            height=400
        )

        st.subheader("📊 结果统计")
        if "样本有效性校验模型" in model_key:
            stats_data = result_df["有效性说明"].value_counts()
            if "无效样本文件（非抗菌肽正负样本）" not in stats_data.index:
                stats_data = pd.concat([pd.Series([0], index=["无效样本文件（非抗菌肽正负样本）"]), stats_data])
        else:
            stats_data = result_df["预测结果"].value_counts()
            if "非抗菌肽（0类）" not in stats_data.index:
                stats_data = pd.concat([pd.Series([0], index=["非抗菌肽（0类）"]), stats_data])

        st.bar_chart(stats_data, use_container_width=True, horizontal=True)

        st.subheader("💾 结果下载（多格式可选）")
        download_files = generate_download_files(result_df, model_key)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.download_button(
                label="📥 Excel格式（.xlsx）",
                data=download_files["excel"][0],
                file_name=download_files["excel"][1],
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary"
            )
        with col2:
            st.download_button(
                label="📥 CSV格式（.csv）",
                data=download_files["csv"][0],
                file_name=download_files["csv"][1],
                mime="text/csv; charset=utf-8",
                type="secondary"
            )
        with col3:
            st.download_button(
                label="📥 TXT格式（.txt）",
                data=download_files["txt"][0],
                file_name=download_files["txt"][1],
                mime="text/plain; charset=utf-8",
                type="secondary"
            )

        if st.button("🔄 重置所有数据", type="secondary"):
            for key in ["uploaded_df", "model_key", "model", "result_df", "predict_msg"]:
                if key in st.session_state:
                    del st.session_state[key]
            st.success("✅ 已重置所有数据，可重新开始检测流程")













