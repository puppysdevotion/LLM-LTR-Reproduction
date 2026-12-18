# 组内数据接口 v1

CSV 使用 UTF-8 BOM，首行字段名，不保存行索引。时间单位为仿真步。

| 交接 | 文件 | 字段或约束 |
|---|---|---|
| 组长 → 模型、调度 | data/processed/{train,val,test}.csv | request_id,prompt,input_length,output_length,length_bucket |
| 组长 → 模型 | data/features/X_{train,val,test}.npz 和 vectorizer.pkl | 每行与同名 CSV 一一对应，维度至多 2000 |
| 模型 → 调度 | results/predictions.csv | request_id,predicted_score |
| 调度 → 实验 | results/simulation_results.csv | run_id,algorithm,request_id,num_requests,batch_size,arrival_time,first_token_time,finish_time,output_length,latency,latency_per_token,max_waiting_time |

request_id 为唯一整数。输入和输出长度为正整数。length_bucket = output_length // 10。模型只读取 prompt 特征。预测分数须为有限数，越小越先执行。测试与预测 ID 集合必须相同，按 ID 一对一连接。

FCFS、ORACLE_SJF、LTR、LTR_FAIR 共用到达序列，只有 ORACLE_SJF 能根据真实长度选择请求。延迟为完成时刻减到达时刻，再除以输出长度即每 token 延迟。最大等待间隔取首 token 等待与相邻 token 间隔的最大值。按实验批次、算法、请求数和并发量分组求平均与 P90，输出 results/tables/summary.csv。
