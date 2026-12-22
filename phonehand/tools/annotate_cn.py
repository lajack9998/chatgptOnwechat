"""Chinese labels on the presentation renders of tools/render_pbr.py: run in the directory holding a_full.png,
b_close.png, c_side.png and h1.png; writes out/img_cn-style 设计图*.png next to them.  Needs a CJK font: WenQuanYi
Zen Hei (apt install fonts-wqy-zenhei) or any CJK .ttf/.ttc given in PHONEHAND_CJK_FONT.  The label positions
are pixel positions in those particular renders."""
import os
from PIL import Image, ImageDraw, ImageFont
F = os.environ.get("PHONEHAND_CJK_FONT", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")
CONCEPT = ["外观概念图：躯干、头、上臂外壳还不是可打印的 CAD", "手、前臂、眼睛和支架是可打印零件"]
def ann(src, dst, title, items, concept=False):
    im = Image.open(src).convert("RGB"); d = ImageDraw.Draw(im)
    f, ft = ImageFont.truetype(F, 46), ImageFont.truetype(F, 64)
    d.rectangle((0,0,im.width,110), fill=(30,34,40)); d.text((40,22), title, font=ft, fill="white")
    for text, (tx,ty), (lx,ly) in items:
        w = d.textlength(text, font=f)
        d.line((tx,ty,lx+w/2,ly+30), fill=(220,60,40), width=5)
        d.ellipse((tx-12,ty-12,tx+12,ty+12), fill=(220,60,40), outline="white", width=3)
        d.rounded_rectangle((lx-18,ly-10,lx+w+18,ly+68), radius=14, fill=(255,255,255), outline=(220,60,40), width=4)
        d.text((lx,ly), text, font=f, fill=(25,25,25))
    if concept:                                   # bottom right: clear of the labels in this render
        fc = ImageFont.truetype(F, 34); w = max(d.textlength(t, font=fc) for t in CONCEPT)
        x, y = im.width - w - 40, im.height - 110
        d.rounded_rectangle((x-14,y-6,x+w+14,y+84), radius=10, fill=(255,243,205), outline=(180,120,0), width=3)
        for i, t in enumerate(CONCEPT):
            d.text((x,y+i*42), t, font=fc, fill=(90,60,0))
    im.save(dst)
ann("a_full.png","设计图1_整机.png","整机：左手悬空拿手机，右手食指点屏幕，头顶双目摄像头当眼睛",[
 ("双目摄像头（眼睛）",(1245,255),(1500,150)),
 ("手机（悬在半空）",(1132,653),(1000,330)),
 ("左手：握住手机",(1030,714),(560,440)),
 ("右手食指：点击屏幕",(1173,602),(1350,370)),
 ("右前臂（内装舵机+肌腱）",(1785,632),(1700,420)),
 ("左前臂",(663,694),(240,560)),
 ("肩关节（齿轮+舵机）",(1887,887),(1820,1080)),
 ("肩关节",(490,887),(120,1000)),
 ("底座（螺丝固定在桌面）",(530,1142),(150,1300)),
 ("眼睛支架杆",(1250,900),(1350,1300))])
ann("b_close.png","设计图2_双手特写.png","特写：左手拿着手机（旧握法），右手食指按屏幕",[
 ("左手拇指（旧握法，没碰手机）",(612,408),(80,170)),
 ("左手掌（PETG 硬壳；旧握法）",(816,1020),(250,1430)),
 ("左手"+"手指扣住机边（旧握法）",(1550,918),(1640,1150)),
 ("手机 + 防滑保护壳",(1295,255),(1350,140)),
 ("食指指尖：软硅胶 + 磁触觉",(1142,653),(700,1500)),
 ("右手掌",(1990,510),(1900,180)),
 ("右手腕关节（舵机）",(2193,898),(1800,1350))])
ann("c_side.png","设计图3_侧面.png","侧面：手机悬空，没有任何支架，陀螺仪感受到的是真实的手部动作",[
 ("手机悬在半空，只靠左手",(1326,867),(1500,1050)),
 ("食指指尖（磁触觉）",(1132,673),(400,1050)),
 ("指节关节（肌腱拉动，像人手）",(1367,592),(700,180)),
 ("左手拇指",(836,459),(300,330)),
 ("左手"+"手指扣住机边（旧握法）",(1357,755),(1650,880)),
 ("手腕：舵机 + 肌腱绞盘",(2142,255),(1550,140))])
ann("h1.png","设计图4_人形机器人.png","人形机器人：大模型当大脑，双目当眼睛，双手玩手机",[
 ("大脑：接 Claude / GPT 等大模型",(1220,220),(1500,140)),
 ("眼睛：双目摄像头（看屏幕）",(1150,330),(140,170)),
 ("左手：悬空握住手机",(1000,1000),(120,1440)),
 ("右手食指：点屏幕",(1170,830),(820,1500)),
 ("右前臂（舵机+肌腱）",(1900,960),(1700,620)),
 ("肩膀 / 上臂外壳",(1650,620),(1800,420))], concept=True)
