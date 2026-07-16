# %%
"""
A股动量单因子回测试验版（小白可用）
"""
import tushare as ts
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import time
import datetime

# 预设区 
TOKEN = "tushare token"
START_DATE = "20260101"
END_DATE = "20260630"
MOMENTUM_WINDOW = 20
FOLDER = "./data"
CAL_FILE = "trade_cal.csv"

# 函数预设
def generate_trade_calendar() -> None:
    """tushare的trade_cal接口有积分限制，因此需用代码生成本地交易日历"""
    start = datetime.date(2010, 1, 1)
    end = datetime.date(2030, 12, 31)
    date_list = []
    current_day = start
    while current_day <= end:
        if current_day.weekday() < 5:
            date_list.append(current_day.strftime("%Y%m%d"))
        current_day += datetime.timedelta(days=1)
    df_cal = pd.DataFrame({"trade_date": date_list})
    df_cal.to_csv(CAL_FILE, index=False)
    print(f"本地交易日历 {CAL_FILE} 已生成")

def load_trade_date_range(start: str, end: str) -> list:
    """读取日历并筛选回测区间交易日"""
    if not os.path.exists(CAL_FILE):
        generate_trade_calendar()
    cal_df = pd.read_csv(CAL_FILE)
    cal_df["trade_date"] = cal_df["trade_date"].astype(str)
    target_df = cal_df[(cal_df["trade_date"] >= start) & (cal_df["trade_date"] <= end)]
    return target_df["trade_date"].tolist()

def download_all_daily(start: str, end: str, pro) -> pd.DataFrame:
    """批量下载日线，限速50次/分钟 time.sleep(1.2)"""
    trade_dates = load_trade_date_range(start, end)
    all_day_data = []
    for day in trade_dates:
        print(f"正在下载交易日：{day}")
        df_single = pro.daily(trade_date=day)
        all_day_data.append(df_single)
        time.sleep(1.2)
    df_total = pd.concat(all_day_data, ignore_index=True)
    save_path = f"{FOLDER}/daily_all_{START_DATE}_{END_DATE}.csv"
    df_total.to_csv(save_path, index=False)
    print(f"日线行情缓存已保存在 {save_path}")
    return df_total

def process_momentum_factor(raw_df: pd.DataFrame, window: int) -> pd.DataFrame:
    """
    因子加工：
    输入：已清洗、含ret的全市场日线
    输出：滚动20日动量因子表
    """
    raw_df = raw_df.sort_values(["ts_code", "trade_date"], ascending=[True, True])
    raw_df["future_ret"] = raw_df.groupby("ts_code")["ret"].shift(-1)
    factor_df = raw_df.groupby("ts_code").apply(
        lambda x: x.assign(momentum = x["ret"].rolling(window).sum())
    ).reset_index() 
    factor_df = factor_df.dropna(subset=["momentum", "future_ret"])   #清理无因子数据
    return factor_df

def calc_layer_return(single_day_df: pd.DataFrame, layer_num: int = 5) -> dict:
    """单日分层平均未来收益"""
    single_day_df["layer"] = pd.qcut(
        single_day_df["momentum"], layer_num, labels=list(range(1, layer_num+1))
    )
    layer_ret = single_day_df.groupby("layer")["future_ret"].mean()
    return layer_ret.to_dict()

def calc_ic(single_day_df: pd.DataFrame) -> float:
    """单日IC：动量因子与未来收益相关系数"""
    ic_corr = single_day_df["momentum"].corr(single_day_df["future_ret"])
    return ic_corr

if __name__ == "__main__":
    pro = ts.pro_api(TOKEN)
    if not os.path.exists(FOLDER):
        os.mkdir(FOLDER)

    # 读取/下载原始日线数据
    cache_path = f"{FOLDER}/daily_all_{START_DATE}_{END_DATE}.csv"
    if os.path.exists(cache_path):
        print("读取本地缓存行情数据...")
        df_raw = pd.read_csv(cache_path, dtype={"ts_code": str, "trade_date": str})
    else:
        print("无本地缓存，开始批量下载日线行情...")
        df_raw = download_all_daily(START_DATE, END_DATE, pro)
        df_raw["ts_code"] = df_raw["ts_code"].astype(str)
        df_raw["trade_date"] = df_raw["trade_date"].astype(str)

    #  数据清洗流水线：计算收益-->剔除停牌-->剔除涨跌停-->剔除重复值 
    df_raw["ret"] = df_raw["close"] / df_raw["pre_close"] - 1
    df_raw = df_raw[(df_raw["vol"] > 0) & (df_raw["amount"] > 0)]
    df_raw = df_raw[(df_raw["ret"] > -0.098) & (df_raw["ret"] < 0.098)]
    df_raw = df_raw.drop_duplicates(subset=["ts_code", "trade_date"])

    # 计算动量因子
    print("开始计算动量因子...")
    df_factor = process_momentum_factor(df_raw, MOMENTUM_WINDOW)
    date_groups = df_factor.groupby("trade_date")

    # 逐日回测：分层收益、IC
    layer_result_dict = {}
    ic_result_list = []
    layer_long_list = []  # 存储每日分层长表，用于后续pivot_table
    print("分层收益与IC回测计算中...")
    for trade_date, daily_data in date_groups:
        layer_avg_ret = calc_layer_return(daily_data, layer_num=5)
        ic_value = calc_ic(daily_data)
        layer_result_dict[trade_date] = layer_avg_ret
        ic_result_list.append({"trade_date": trade_date, "ic": ic_value})
        # 保存当日分层数据，用于透视表绘图
        temp = pd.DataFrame(layer_avg_ret.items(), columns=["layer", "future_ret"])
        temp["trade_date"] = trade_date
        layer_long_list.append(temp)

    # 输出IC结果文件
    ic_df = pd.DataFrame(ic_result_list)
    ic_save_path = f"{FOLDER}/ic_result.csv"
    ic_df.to_csv(ic_save_path, index=False)
    print(f"\nIC时序结果已保存至 {ic_save_path}")
    print(f"因子平均IC：{ic_df['ic'].mean():.4f}")
    print(f"因子IC绝对值均值：{abs(ic_df['ic']).mean():.4f}")

    """下面是画图输出"""
    layer_all = pd.concat(layer_long_list)
    layer_pivot = pd.pivot_table(
        data=layer_all,
        index="trade_date",
        columns="layer",
        values="future_ret"
    )
    layer_pivot.index = pd.to_datetime(layer_pivot.index)
    # 计算分层累计净值曲线
    cum_net = (1 + layer_pivot).cumprod()


    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

# 动量因子累计净值分层曲线
    plt.figure(figsize=(12, 6))
    for col in cum_net.columns:
        plt.plot(cum_net.index, cum_net[col], label=f"分层{col}")
    plt.title("动量因子5分层累计净值曲线")
    plt.xlabel("日期")
    plt.ylabel("累计净值")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(f"{FOLDER}/layer_net_value.png", dpi=300)
    plt.show()

    # IC时序图
    plt.figure(figsize=(12, 4))
    ic_df["trade_date"] = pd.to_datetime(ic_df["trade_date"])
    plt.plot(ic_df["trade_date"], ic_df["ic"], color="#2E86AB")
    plt.axhline(y=0, linestyle="--", color="gray")
    plt.title("因子IC时序走势")
    plt.savefig(f"{FOLDER}/ic_series.png", dpi=300)
    plt.show()
    
    #IC分布直方图
    plt.hist(ic_df["ic"], bins=20)
    plt.title("IC分布直方图")
    plt.show()

# %%



