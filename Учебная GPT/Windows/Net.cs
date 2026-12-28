// Прямой проход GPT для Windows. Архитектура и порядок весов соответствуют gpt.py.
using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using System.Text;
using System.Text.RegularExpressions;
using System.Reflection;

public class Net {
    const int Width=32, Window=16, Vocab=28, Head=8;
    public string[] Words = new string[Vocab];
    double[] token, position, norm, bias, output;
    Layer[] layers;
    static double[] Read(BinaryReader br, int n) {
        double[] a=new double[n];
        for(int i=0;i<n;++i) a[i]=br.ReadSingle();
        return a;
    }
    Net(BinaryReader b) {
        for(int i=0;i<Vocab;i++) Words[i]=Encoding.UTF8.GetString(b.ReadBytes(b.ReadInt32()));
        token=Read(b,Vocab*Width); position=Read(b,Window*Width);
        layers=new Layer[]{new Layer(b),new Layer(b)};
        norm=Read(b,Width); bias=Read(b,Width); output=Read(b,Width*Vocab);
    }
    public static Net[] Load() {
        using(var b=new BinaryReader(typeof(Net).Assembly.GetManifestResourceStream("weights.bin"))) {
            return new Net[]{new Net(b),new Net(b)};
        }
    }
    // У каждого выхода линейного слоя своя строка в таблице весов.
    static double[] Linear(double[] x, double[] w, double[] b) {
        double[] y=new double[w.Length/x.Length];
        for(int i=0,k=0;i<y.Length;i++) {
            double sum=b==null ? 0 : b[i];
            for(int j=0;j<x.Length;j++) sum+=x[j]*w[k++];
            y[i]=sum;
        }
        return y;
    }
    static double[] Normalize(double[] x,double[] w,double[] b) {
        double m=x.Average(),v=0;
        foreach(double a in x) v+=(a-m)*(a-m);
        double scale=1/Math.Sqrt(v/x.Length+1e-5);
        var y=new double[x.Length];
        for(int i=0;i<x.Length;i++) y[i]=(x[i]-m)*scale*w[i]+b[i];
        return y;
    }
    public static double[] Softmax(double[] x) {
        double max=x.Max();
        double[] a=x.Select(z=>Math.Exp(z-max)).ToArray();
        double sum=a.Sum();
        for(int i=0;i<a.Length;i++) a[i]/=sum;
        return a;
    }
    // GELU(x) = x * Phi(x). Приближение функции ошибок для .NET Framework.
    static double Gelu(double x) {
        if(x==0) return 0;
        double z=Math.Abs(x)/Math.Sqrt(2), t=1/(1+0.3275911*z);
        double tail=(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.Exp(-z*z);
        return x*(x>0 ? 1-0.5*tail : 0.5*tail);
    }
    class Layer {
        double[] n1,b1,qkv,outW,outB,n2,b2,fc1,fb1,fc2,fb2;
        public Layer(BinaryReader b) {
            n1=Read(b,32); b1=Read(b,32); qkv=Read(b,96*32);
            outW=Read(b,32*32); outB=Read(b,32);
            n2=Read(b,32); b2=Read(b,32);
            fc1=Read(b,128*32); fb1=Read(b,128);
            fc2=Read(b,32*128); fb2=Read(b,32);
        }
        public void Forward(double[][] x) {
            double[][] q=x.Select(r=>Linear(Normalize(r,n1,b1),qkv,null)).ToArray();
            for(int i=0;i<x.Length;i++) {
                double[] joined=new double[Width];
                for(int h=0;h<Width;h+=Head) {
                    // Каузальная маска. Для позиции i доступны только ключи от 0 до i.
                    double[] scores=new double[i+1];
                    for(int j=0;j<=i;j++) {
                        for(int k=h;k<h+Head;k++) scores[j]+=q[i][k]*q[j][Width+k];
                        scores[j]/=Math.Sqrt(Head);
                    }
                    double[] a=Softmax(scores);
                    for(int j=0;j<=i;j++)
                        for(int k=h;k<h+Head;k++) joined[k]+=a[j]*q[j][2*Width+k];
                }
                double[] att=Linear(joined,outW,outB);
                for(int k=0;k<Width;k++) x[i][k]+=att[k];
                double[] hidden=Linear(Normalize(x[i],n2,b2),fc1,fb1);
                for(int k=0;k<hidden.Length;k++) hidden[k]=Gelu(hidden[k]);
                double[] y=Linear(hidden,fc2,fb2);
                for(int k=0;k<Width;k++) x[i][k]+=y[k];
            }
        }
    }
    double[] Forward(List<int> ids) {
        int n=Math.Min(Window,ids.Count);
        double[][] x=new double[n][];
        for(int i=0;i<n;i++) {
            x[i]=new double[Width];
            for(int j=0;j<Width;j++) x[i][j]=token[ids[ids.Count-n+i]*Width+j]+position[i*Width+j];
        }
        foreach(Layer layer in layers) layer.Forward(x);
        return Linear(Normalize(x[n-1],norm,bias),output,null);
    }
    public string Generate(string prompt, out double[] scores, out string note) {
        scores=null;
        List<int> ids=new List<int>();
        List<string> unknown=new List<string>();
        foreach(Match m in Regex.Matches(prompt.ToLowerInvariant(),@"[\p{L}\p{N}_]+|[^\p{L}\p{N}_\s]")) {
            int id=Array.IndexOf(Words,m.Value);
            if(id<0 && !unknown.Contains(m.Value)) unknown.Add(m.Value);
            ids.Add(Math.Max(0,id));
        }
        if(ids.Count==0) throw new ArgumentException("Введите начало рассказа.");
        note=unknown.Count==0 ? "" : "Вне словаря — "+String.Join(", ",unknown.Take(4))+". Использован код 0. ";
        if(ids.Count>Window) note+="Учтены последние 16 токенов.";
        var result=new List<string>();
        for(int i=0;i<12;i++) {
            double[] logits=Forward(ids);
            if(i==0) scores=logits;
            int next=Array.IndexOf(logits,logits.Max());
            if(next==1) break;
            ids.Add(next);result.Add(Words[next]);
        }
        return String.Join(" ",result).Replace(" .",".");
    }
}
