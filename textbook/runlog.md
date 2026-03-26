python3.11 

![image-20260322205249455](C:\Users\pc\AppData\Roaming\Typora\typora-user-images\image-20260322205249455.png)

数据检查

![image-20260326143025343](C:\Users\pc\AppData\Roaming\Typora\typora-user-images\image-20260326143025343.png)

修改7.3  sasrec_id_full_l40.yaml  20改为40轮，patience 4到5

仍然new best，改为80轮，patience到8

sasrec_id_full_l40.yaml new best 为80，但后五轮平均提升小于0.0005

sasrec_text_full_l40.yaml改为80轮，patience到8

sasrec_text_full_l40，76早停，符合应优于SASRec(ID)

sasrec_text_image_full_l40 也改80轮，patience 8

sasrec_text_image_full_l40  59早停 符合不应明显差于SASRec+Text

pamsrec_base_full_l40.yaml 改80轮，patience 10

pamsrec_base_full_l40.yaml 48轮早停，符合最强

pamsrec_full_l40.yaml 改80轮，patience 10

PAMSRec-Full 48轮早停，符合接近略弱于base

ablation四个都改60轮，patience 8

wotext 55早停，符合略弱于base

woimage 55早停，符合略弱于base

wogate 60跑满，但后五轮平均提升小于0.0005，符合略弱于base

wograph 46早停，符合接近base

video_games_full_l40 改60-8

汇总overall

![image-20260325143015659](C:\Users\pc\AppData\Roaming\Typora\typora-user-images\image-20260325143015659.png)

冷启动桶评估符合

- `11+` 桶最高
- `4-10` 中等
- `1-3` 很难
- `0` 可能很低甚至接近 0
- `PAMSRec-Base` 最好

gate权重分析 符合不同bucket权重模式不同

构造 synthetic zero-shot split

![image-20260325145156772](C:\Users\pc\AppData\Roaming\Typora\typora-user-images\image-20260325145156772.png)

pamsrec_base_full_l40.yaml 改回80-8

video_games_full_l40_zero_shot 改80-8

zero_shot_sasrec_id 跑满80，但后五轮平均提升小于0.0005

sasrec_text 64轮早停

sasrec_text_image 61轮早停

pamsrec_base_full_l40 42早停，符合最好

符合count必须与 synthetic split builder 打印的 test zero-shot rows 对齐

study

![image-20260326142253302](C:\Users\pc\AppData\Roaming\Typora\typora-user-images\image-20260326142253302.png)
