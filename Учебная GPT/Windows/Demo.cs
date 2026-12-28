using System;
using System.Drawing;
using System.Windows.Forms;
using System.Linq;
using System.Globalization;
using System.Reflection;

[assembly: AssemblyTitle("Учебная GPT")]
[assembly: AssemblyDescription("Генерация коротких рассказов о транспорте")]
[assembly: AssemblyVersion("1.0.0.0")]

public class Demo : Form {
    Net[] models=Net.Load();
    Color ink=Color.FromArgb(22,45,56), muted=Color.FromArgb(74,97,110),
          teal=Color.FromArgb(0,104,101), paper=Color.FromArgb(246,249,250);
    TextBox input;
    ComboBox version;
    Label result,info,explanation;
    Label[] names=new Label[5],percents=new Label[5];
    Panel[] bars=new Panel[5];
    Font Face(float size,bool bold) { return new Font("Segoe UI",size,bold?FontStyle.Bold:FontStyle.Regular,GraphicsUnit.Point); }
    Label TextAt(Control parent,string text,int x,int y,int w,int h,float size,Color color,bool bold=false) {
        Label l=new Label{Text=text,Bounds=new Rectangle(x,y,w,h),ForeColor=color,Font=Face(size,bold),UseMnemonic=false,BackColor=Color.Transparent,TextAlign=ContentAlignment.MiddleLeft,AutoEllipsis=true};
        parent.Controls.Add(l);return l;
    }
    Button ActionAt(string label,int x,int y,int w,int h,bool primary,EventHandler click) {
        Button b=new Button{Text=label,Bounds=new Rectangle(x,y,w,h),FlatStyle=FlatStyle.Flat,
            BackColor=primary?teal:Color.White,ForeColor=primary?Color.White:teal,Cursor=Cursors.Hand,Font=Face(primary?11:10,true)};
        b.FlatAppearance.BorderSize=primary?0:1;
        b.FlatAppearance.BorderColor=Color.FromArgb(198,217,217);
        b.Click+=click;Controls.Add(b);return b;
    }
    public Demo() {
        Text="Учебная GPT  —  Генерация текста";ClientSize=new Size(780,636);
        BackColor=paper;Font=Face(11,false);StartPosition=FormStartPosition.CenterScreen;
        FormBorderStyle=FormBorderStyle.FixedSingle;MaximizeBox=false;
        TextAt(this,"Учебная GPT",28,16,450,42,21,ink,true);
        TextAt(this,"Короткие рассказы о транспорте",30,58,450,25,11,muted);
        TextAt(this,"Версия модели",518,16,230,23,10,muted,true);
        version=new ComboBox{Location=new Point(520,45),Width=228,DropDownStyle=ComboBoxStyle.DropDownList,AccessibleName="Версия модели"};
        version.Items.AddRange(new string[]{"7 эпох  ·  лучшая","30 эпох  ·  последняя"});version.SelectedIndex=0;
        Controls.Add(version);
        TextAt(this,"Начало рассказа",29,103,620,28,12,ink,true);
        Panel frame=new Panel{Bounds=new Rectangle(32,138,548,42),BackColor=Color.White,BorderStyle=BorderStyle.FixedSingle};
        Controls.Add(frame);
        input=new TextBox{Text="утром антон пришёл на вокзал.",Bounds=new Rectangle(10,8,522,26),BorderStyle=BorderStyle.None,Font=Face(12,false),ForeColor=ink,MaxLength=500,AccessibleName="Начало рассказа"};
        frame.Controls.Add(input);
        AcceptButton=ActionAt("Продолжить",592,138,156,42,true,delegate{Predict();});
        TextAt(this,"Примеры",30,192,87,32,10,muted);
        string[] labels={"Вокзал","Причал","Аэродром","Автостанция"};
        string[] places={"вокзал","причал","аэродром","автостанцию"};
        int offset=119;
        for(int i=0;i<4;i++) {
            var place=places[i];int width=new[]{94,93,113,139}[i];
            ActionAt(labels[i],offset,192,width,32,false,delegate{
                input.Text="утром антон пришёл на "+place+". через минуту появился белый";Predict();
            });
            offset+=width+8;
        }
        ActionAt("Очистить",636,192,112,32,false,delegate{input.Clear();input.Focus();});
        Panel box=new Panel{Bounds=new Rectangle(32,247,716,110),BackColor=Color.FromArgb(224,241,237)};
        Controls.Add(box);
        TextAt(box,"Продолжение",14,7,675,23,10,teal,true);
        result=TextAt(box,"",14,30,684,72,13,ink,true);
        info=TextAt(this,"",30,361,721,29,10,muted);
        TextAt(this,"Вероятности следующего токена",29,399,600,30,13,ink,true);
        explanation=TextAt(this,"",30,430,721,22,10,muted);
        for(int i=0;i<5;i++){
            int y=460+27*i;
            names[i]=TextAt(this,"",30,y,144,26,10.5f,ink,i==0);
            Panel track=new Panel{Bounds=new Rectangle(181,y+9,470,9),BackColor=Color.FromArgb(222,231,236)};
            Controls.Add(track);
            bars[i]=new Panel{Height=9,Width=0,BackColor=i==0?teal:Color.FromArgb(106,149,162)};
            track.Controls.Add(bars[i]);
            percents[i]=TextAt(this,"",655,y,93,26,10.5f,ink,i==0);percents[i].TextAlign=ContentAlignment.MiddleRight;
        }
        TextAt(this,"Словарь — 28 токенов. Модель обучена на 192 рассказах одного вида.",29,601,722,24,9.5f,muted);
        input.TextChanged+=delegate{ResetResult();};
        version.SelectedIndexChanged+=delegate{Predict();};
        Shown+=delegate{input.Focus();input.SelectAll();};
        Predict();
    }
    void ResetResult() {
        result.Text="Введите начало рассказа и нажмите Enter.";
        info.Text="";explanation.Text="";
        for(int i=0;i<5;i++){names[i].Text="";bars[i].Width=0;percents[i].Text="";}
    }
    void Predict() {
        string prompt=input.Text.Trim();
        if(prompt.Length==0){ResetResult();return;}
        Net n=models[version.SelectedIndex];double[] scores;string msg;
        string text=n.Generate(prompt,out scores,out msg);
        result.Text=text.Length==0?"Сразу выбран конец рассказа.":text;
        info.Text=msg.Length==0?"Каждый раз выбирается самый вероятный токен.":msg;
        explanation.Text="Пять самых вероятных вариантов на первом шаге генерации.";
        double[] p=Net.Softmax(scores);
        int[] order=Enumerable.Range(0,p.Length).OrderByDescending(i=>p[i]).Take(5).ToArray();
        for(int i=0;i<5;i++) {
            int k=order[i];
            names[i].Text=k==1?"Конец текста":k==0?"Вне словаря":k==2?"Точка":n.Words[k];
            bars[i].Width=(int)Math.Round(470*p[k]);
            percents[i].Text=p[k]<0.00005?"< 0,01 %":(p[k]*100).ToString("F2",CultureInfo.GetCultureInfo("ru-RU"))+" %";
        }
    }
    [STAThread] public static void Main(){
        Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);
        Application.Run(new Demo());
    }
}
