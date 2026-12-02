import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";

const root = process.cwd();
const runtime = process.argv[2];
const { Presentation, PresentationFile } = await import(pathToFileURL(path.join(runtime, "@oai/artifact-tool/dist/artifact_tool.mjs")));
const out = path.join(root, "tmp/canva-defense-assets");
const figures = path.join(root, "docs/thesis/latex/figures");
const manuscript = "Nguồn: khóa luận, ";
const deck = Presentation.create({slideSize:{width:1280,height:720}});
const [ink, teal, paper, faint, muted] = ["#0B2545","#0A716D","#F7F4EC","#DBEEE8","#43536A"];
const font = "Arial";
const quiet = {style:"solid",fill:"none",width:0};

function box(s, label, x, y, w, h, o={}) {
  const el = s.shapes.add({name:o.name??label.slice(0,45),geometry:o.fill?"rect":"textbox",position:{left:x,top:y,width:w,height:h},fill:o.fill??"none",line:quiet});
  el.text = label;
  el.text.style = {typeface:font,fontSize:o.size??26,color:o.color??ink,bold:o.bold??false,alignment:o.align??"left",verticalAlignment:o.valign??"middle",insets:o.fill?12:0};
  return el;
}
function page(title, note) {
  const s = deck.slides.add();
  s.background.fill = paper;
  if(title) {
    box(s,title,72,50,1136,100,{size:39,bold:true});
    box(s,"",72,162,95,5,{fill:teal,name:"Vạch nhấn"});
  }
  s.speakerNotes.text = note;
  return s;
}
function caption(s,label,x,y,w) { box(s,label,x,y,w,44,{size:20,color:muted,align:"center"}); }
function foot(s,label) { box(s,label,72,623,1136,55,{size:20,color:muted}); }
async function img(s, file, x,y,w,h, alt) {
  const blob=await fs.readFile(file);
  s.images.add({name:alt,altText:alt,blob,contentType:"image/png",fit:"contain",position:{left:x,top:y,width:w,height:h}});
}
function rows(s, items, y=205, gap=120) {
  items.forEach(([label,copy],i)=>{
    box(s,label,72,y+i*gap,285,76,{size:26,bold:true,color:teal});
    box(s,copy,380,y+i*gap,828,84,{size:25});
  });
}
function table(s, values, x=72,y=225,w=1136,h=255,widths) {
  const columns=values[0].length;
  const t=s.tables.add({rows:values.length,columns,left:x,top:y,width:w,height:h,values,columnWidths:widths});
  for(let r=0;r<values.length;r++) for(let c=0;c<columns;c++) {
    const cell=t.getCell(r,c);
    cell.fill=r===0?faint:r%2?"#FFFFFF":paper;
    cell.text.style={typeface:font,fontSize:25,bold:r===0||c===0,color:ink,alignment:c===0?"left":"center",verticalAlignment:"middle"};
  }
  t.borders.assign({style:"solid",fill:"#CDDAD6",width:1});
  return t;
}
function stat(s,value,label,x,y,w) {
  box(s,value,x,y,w,106,{size:76,bold:true,color:teal});
  box(s,label,x,y+111,w,75,{size:24,valign:"top"});
}

let s=page("",manuscript+"bìa khóa luận. 18 giây.");
await img(s,path.join(root,"docs/thesis/latex/assets/UET.png"),72,67,82,82,"Logo Trường Đại học Công nghệ");
box(s,"ĐẠI HỌC QUỐC GIA HÀ NỘI\nTRƯỜNG ĐẠI HỌC CÔNG NGHỆ",177,71,860,75,{size:24,bold:true});
box(s,"Nâng cao khả năng xử lý tác vụ chuỗi dài cho mô hình VLA trong điều khiển Robot",72,192,1110,222,{size:53,bold:true});
box(s,"Lưu Quang Linh",72,450,1136,49,{size:35,bold:true,color:teal});
box(s,"Hướng dẫn: PGS.TS. Nguyễn Việt Hà\nĐồng hướng dẫn: PGS.TS. Hoàng Văn Xiêm\nHà Nội, 2026",72,514,1136,110,{size:22,color:muted});

s=page("Cảnh gần như giống nhau, quyết định khác nhau",manuscript+"Hình 1.1, LIBERO-Mem T3. 54 giây.");
await img(s,path.join(figures,"nhap-nhang-t3-1.png"),100,190,500,350,"T3 sau lần trả bát thứ nhất");
await img(s,path.join(figures,"nhap-nhang-t3-3.png"),680,190,500,350,"T3 sau lần trả bát thứ ba");
caption(s,"1/3 chu kỳ · Làm tiếp",100,544,500);
caption(s,"3/3 chu kỳ · Giữ yên",680,544,500);
foot(s,"Số chu kỳ đã hoàn thành nằm trong lịch sử thao tác.");

s=page("X-VLA làm đủ chu kỳ rồi vẫn gắp tiếp",manuscript+"Chương 4, E2. Video agentview X-VLA F1, T1 unseen state 1, demo_102, nhánh không dừng. 48 giây.");
await img(s,path.join(out,"t1-khong-dung-01.png"),72,205,325,325,"T1 không dừng, khung 130");
await img(s,path.join(out,"t1-khong-dung-02.png"),430,205,325,325,"T1 không dừng, khung 165");
caption(s,"Khung 130",72,542,325);
caption(s,"Khung 165",430,542,325);
stat(s,"1/1","chu kỳ đã hoàn thành",814,221,390);
box(s,"Robot tiếp tục thao tác và kết thúc lượt ở trạng thái vượt mốc.",814,424,386,130,{size:25});
foot(s,"Ca T1 · X-VLA F1 · Trạng thái 1 (demo_102)");

s=page("Sự kiện đã xác nhận trong điều khiển VLA",manuscript+"Chương 2, tổng quan MEM, MemoryVLA, EventSync. 36 giây.");
rows(s,[["Biểu diễn lịch sử","Lưu mốc thao tác kèm bằng chứng và thời điểm có thể sử dụng."],["Điều khiển theo tiến độ","Dùng mốc đã xác nhận để cập nhật ngữ cảnh và quyết định lúc giữ yên."]],240,151);

s=page("Lịch sử thao tác giúp robot quyết định lúc dừng như thế nào?",manuscript+"Chương 1, câu hỏi nghiên cứu. 54 giây.");
rows(s,[["RQ1 · Lời nhắc","Bộ nhớ sự kiện ảnh hưởng thế nào đến hành động và thành công?"],["RQ2 · Điều phối","Bằng chứng sự kiện giúp kiểm soát chu kỳ và thời điểm dừng ra sao?"],["RQ3 · Duy trì kỹ năng","Hai mô hình giữ kỹ năng gốc thế nào sau tinh chỉnh?"]],205,125);

s=page("Vòng điều khiển với bộ nhớ sự kiện",manuscript+"Hình 3.1 và mục cơ chế dừng ngoại vi, Chương 3. Bố cục rút gọn cho bản chiếu. 66 giây.");
let node=(text,x,y,w,h,color=faint)=>box(s,text,x,y,w,h,{size:23,bold:true,fill:color,align:"center"});
let arrow=(mark,x,y,w=54,h=44)=>box(s,mark,x,y,w,h,{size:34,color:teal,align:"center"});
node("Quan sát robot\nẢnh và trạng thái",72,196,230,90);
arrow("→",304,220);
node("Bộ ghi sự kiện\nXác nhận và tích lũy tiến độ",360,196,390,90);
arrow("↓",520,285);
node("Ngữ cảnh ≤ 48 token",360,333,390,65);
arrow("↓",520,400);
node("Chính sách VLA",360,444,390,65);
arrow("→",751,455);
node("Bộ điều phối",826,427,382,82);
node("Số chu kỳ đã xác nhận",826,333,382,65);
arrow("↓",989,396);
arrow("→",762,220);
node("Bộ đếm hợp nhất\nMốc thị giác và proprio",826,196,382,90);
arrow("↓",989,285);
arrow("↓",989,516);
node("Robot thực thi hoặc giữ yên",826,563,382,70);
box(s,"Ở lượt kế tiếp, quan sát mới cập nhật bộ ghi và đi vào VLA.",72,574,683,53,{size:20,color:muted});
box(s,"VLA cấp đoạn hành động. Bộ điều phối chọn thực thi, truy vấn sớm hoặc dừng.",72,652,1136,38,{size:19,color:muted});

s=page("Một sự kiện mang bằng chứng và thời điểm khả dụng",manuscript+"Chương 3, hình trục bằng chứng và mệnh đề không nhìn trước. 72 giây.");
await img(s,path.join(out,"truc-bang-chung.png"),72,196,1136,330,"Trục thời gian bằng chứng trong khóa luận");
foot(s,"Chỉ sử dụng sự kiện từ thời điểm xác nhận. Khi thiếu bằng chứng, giữ trạng thái chưa xác định.");

s=page("Đủ số chu kỳ và kẹp đã mở thì giữ yên",manuscript+"Chương 3, quy tắc dừng và hợp nhất bằng chứng. 72 giây.");
rows(s,[["1. Tích lũy","Đếm mốc từ thị giác V4 và trạng thái đầu gắp. Mỗi pha kẹp tăng tối đa một lần."],["2. Kiểm tra","Tại ranh giới truy vấn, kiểm tra đã đủ N chu kỳ và kẹp mở ít nhất 0,055 m."],["3. Giữ yên","Khi đủ điều kiện, giữ tư thế hiện tại với kẹp mở."]],205,124);
foot(s,"Tín hiệu proprio phục vụ quyết định dừng.");

s=page("Tái lập môi trường và thiết kế đối chứng",manuscript+"Chương 4, Hình 4.1. 90 giây. Nêu phần trực tiếp thực hiện: kiểm tra tái lập, xây bộ ghi, tích hợp hai mô hình, đối chiếu từng lượt.");
await img(s,path.join(figures,"tai-lap-chai-cong-bo.png"),72,205,270,267,"Chai trong khung hình công bố");
await img(s,path.join(figures,"tai-lap-chai-replay.png"),361,205,270,267,"Chai trong mô phỏng phát lại");
caption(s,"Demo công bố",72,478,270);
caption(s,"Sau khởi động khi phát lại",361,478,270);
box(s,"SmolVLA và X-VLA",691,212,520,53,{size:32,bold:true,color:teal});
box(s,"T1, T3 đo thao tác theo chu kỳ. LIBERO-10 đo duy trì kỹ năng.",691,287,517,96,{size:24});
box(s,"B0: gốc. F0: tinh chỉnh không bộ nhớ. F1: tinh chỉnh có bộ nhớ. F1-off: tắt lời nhắc khi đánh giá F1.",691,402,517,132,{size:24});
foot(s,"demo_33: chai nghiêng quá 90° ngay trong khởi động, trước hành động đầu tiên.");

s=page("Lời nhắc cải thiện tiến độ X-VLA, thành công vẫn 0/40",manuscript+"Chương 4, E2. SCR đo tỷ lệ mốc chu kỳ hoàn thành. 66 giây.");
table(s,[["Mô hình","F0 thành công","F1 thành công"],["X-VLA","0/40","0/40"],["SmolVLA","4/40","0/40"]],72,210,1136,237,[416,360,360]);
box(s,"0,350 lên 0,492",72,487,500,66,{size:48,bold:true,color:teal});
box(s,"SCR của X-VLA từ F0 sang F1",72,560,500,48,{size:23});
box(s,"16/40",650,487,500,66,{size:48,bold:true,color:teal});
box(s,"lượt X-VLA F1 làm đủ chu kỳ rồi vượt mốc",650,560,558,48,{size:23});

s=page("Truy vấn sớm đã hoạt động, lỗi vượt mốc vẫn còn",manuscript+"Chương 4, D2. 39 giây.");
stat(s,"22/24","lượt X-VLA có truy vấn sớm ở chế độ theo sự kiện",72,214,486);
table(s,[["Chế độ","Vượt mốc T1","Thành công"],["Giám sát","11/12","0/24"],["Theo sự kiện","10/12","0/24"]],570,215,638,235,[220,205,213]);

s=page("Hai nguồn bằng chứng kết hợp bắt được 20/35 mốc",manuscript+"Chương 4, bảng độ phủ mốc. 48 giây.");
table(s,[["Nguồn","Độ phủ trên quỹ đạo X-VLA"],["Thị giác","17–20%"],["Proprio","51%"],["Hợp nhất","57%"]],72,204,1136,325,[580,556]);
foot(s,"Hợp nhất đạt 99% trên demo phát triển. Khoảng Wilson 95% trên E2 là 41–72%.");

s=page("Dừng theo lịch sử sự kiện đưa X-VLA từ 0/40 lên 9/40",manuscript+"Chương 4, E2 vòng kín trong mô phỏng. Nguồn ca T1: decisions.jsonl và memory_halt.json ở xvla_e2_f1_halt_h3_20261123, T1 F1 unseen state 1. Phát lại và vòng kín đều đạt 9/40 nhưng đổi kết quả ở hai trạng thái. 120 giây.");
stat(s,"0/40 → 9/40","cùng 40 trạng thái X-VLA F1, chạy vòng kín trong mô phỏng",72,190,540);
box(s,"T1: 8/20     T3: 1/20",72,388,510,53,{size:30,bold:true});
box(s,"9 lượt dừng kịp đều thành công.\n2 lượt dừng sớm đều thất bại.",72,454,515,104,{size:24});
await img(s,path.join(out,"t1-co-dung-01.png"),626,208,260,260,"T1 có dừng, trạng thái 1, khung 120");
await img(s,path.join(out,"t1-co-dung-02.png"),922,208,260,260,"T1 có dừng, trạng thái 1, khung 130");
caption(s,"120 · Đủ chu kỳ, kẹp còn đóng",610,481,293);
caption(s,"130 · Kẹp đã mở, giữ yên",911,481,285);
foot(s,"Ca T1, trạng thái 1 · Bộ đếm đã đủ tại truy vấn bước 120. Bộ điều phối dừng ở bước 130.");

s=page("Kiểm tra thăm dò trên 12 trạng thái khác",manuscript+"Chương 4, thăm dò seen-12. 51 giây.");
stat(s,"0/12 → 6/12","số lượt thành công khi bật cơ chế dừng",72,205,710);
box(s,"6 cặp cải thiện. 6 cặp giữ nguyên.",72,420,1136,55,{size:29,bold:true});
foot(s,"Trạng thái chưa dùng để chọn cấu hình dừng. Wilson 95%: 25–75%. Kiểm định dấu hai phía: p = 0,031.");

s=page("Mức duy trì kỹ năng khác nhau giữa hai mô hình",manuscript+"Chương 4, E6. 66 giây.");
table(s,[["Mô hình","B0","F0","F1-off"],["SmolVLA","37/50","32/50","23/50"],["X-VLA","47/50","44/50","46/50"]],72,226,1136,263,[398,246,246,246]);
foot(s,"50 trạng thái LIBERO-10 ghép cặp. SmolVLA F0 so với F1-off: McNemar p = 0,035.");

s=page("Tiến độ đã xác nhận cho bộ điều phối biết lúc dừng",manuscript+"Chương 4 và kết luận. 60 giây.");
rows(s,[["RQ1 · Lời nhắc","Chưa cải thiện số lượt thành công trong E2."],["RQ2 · Dừng theo sự kiện","X-VLA đạt 9/40 khi dùng tiến độ đã xác nhận, chủ yếu ở T1."],["RQ3 · Duy trì kỹ năng","Hai mô hình có mức thay đổi khác nhau sau tinh chỉnh."]],196,110);
foot(s,"Kết quả trong mô phỏng với một seed. Kiểm chứng trên nhiều tác vụ và lịch sử gián đoạn là bước tiếp theo.");

s=page("", "Hỏi đáp.");
box(s,"Em xin cảm ơn Hội đồng",72,228,1136,130,{size:69,bold:true});
box(s,"Hỏi đáp",72,382,1136,58,{size:34,bold:true,color:teal});

const backup=[
["B1 · Đóng góp so với các hướng liên quan",[["Biểu diễn","Trong đối chiếu với MEM, MemoryVLA và EventSync, khóa luận nhấn vào bằng chứng và thời điểm xác nhận."],["Sử dụng","Cùng lịch sử hỗ trợ lời nhắc và điều kiện dừng."],["Kiểm chứng","Đo riêng bộ ghi, tiến độ và thành công vòng kín."]]],
["B2 · SmolVLA F1 đạt 0/40",[["E2","F0 đạt 4/40 thành công, F1 đạt 0/40. SCR lần lượt 0,208 và 0,042."],["E6","F0 đạt 32/50, F1-off đạt 23/50. Nguyên nhân cụ thể vẫn mở."],["Điều kiện dừng","Quy tắc dừng cần chính sách đi tới mốc mục tiêu."]]],
["B3 · Hướng huấn luyện VLA tự dừng",[["Minh họa","Demo có khoảng 20 khung đứng yên ở cuối. Bộ xử lý dữ liệu X-VLA bỏ phần lớn."],["Nhãn kết thúc","Đã chuẩn bị nhãn từ bộ nhớ. Đầu dự đoán dừng là hướng phát triển."]]],
["B5 · Kiểm chứng phát lại bằng vòng kín",[["Phát lại","7/8 lượt kiểm tra tái hiện đúng kết quả cuối."],["Vòng kín","Bước dừng trùng phát lại ở 40/40 lượt. Kết quả hai lượt đổi theo hai chiều."],["Sai lệch","T1 trạng thái 4 lệch 1,75 cm tại bước dừng. T3 trạng thái 15 thành công khi chạy vòng kín."]]],
["B6 · Nguồn bằng chứng và bộ đếm tiến độ",null],
["B7 · Các mốc proprio bỏ sót",[["11 trên 17","Nhấc thấp dưới 8 cm."],["3 trên 17","Độ cao điểm chạm đáy vượt ngưỡng."],["3 trên 17","Một mốc thiếu pha kẹp. Hai mốc nhấc trước thời điểm quy định."]]],
["B8 · Phạm vi kết luận",[["E2","40 trạng thái ghép cặp và một seed. T3 có 1/20 lượt thành công với cơ chế dừng."],["Thăm dò","12 trạng thái khác. Sáu cặp cải thiện, sáu không đổi."],["Mở rộng","Cần thêm seed, tác vụ nhiều chu kỳ và phép thử che khuất riêng."]]],
["B9 · Phạm vi tác vụ T1 và T3",null],
["B10 · So sánh khả năng duy trì giữa hai mô hình",[["Khác biệt nền","Hai mô hình khác kích thước, số tham số tinh chỉnh, biểu diễn hành động và checkpoint."],["X-VLA","B0 so với F0: p = 0,375. F0 so với F1-off: p = 0,727."]]],
["B11 · Giá trị của thời điểm khả dụng",[["Tính không nhìn trước","Ngữ cảnh tại bước q phụ thuộc vào các sự kiện đã khả dụng đến q."],["Quy tắc dừng","Bộ điều phối chỉ sử dụng bằng chứng đã xuất hiện khi quyết định dừng."],["Cửa sổ can thiệp","Dừng hữu ích khi chính sách đạt mục tiêu và bộ ghi xác nhận trước lúc vượt mốc."]]],
["B12 · Độ trễ khi triển khai",[["Bộ ghi","Khoảng 800 ms mỗi khung, phần lớn thời gian là phát hiện đối tượng."],["Thời gian chạy","Trung vị SmolVLA tăng từ 213 s lên 1.066 s mỗi lượt."],["Hướng giảm tải","Ghi thưa và xử lý bất đồng bộ."]]],
["B13 · Ngân sách lời nhắc",[["Độ dài điển hình","Trung bình 21 token ở T1 và 26 token ở T3."],["Rút gọn","Ngân sách 2/3 còn giữ được dữ kiện. Mức 1/3 làm mất dữ kiện."]]],
["B14 · Can thiệp vào lời nhắc tại một truy vấn",[["Ba ca thử","Bỏ đoạn văn bản bộ nhớ và đo thay đổi hành động."],["Chênh lệch L2","SmolVLA: 0,15–0,19. X-VLA: 0,009."],["Diễn giải","Bỏ đoạn văn bản cũng đổi số token. Phép thử đo phản ứng cục bộ."]]],
];
for(const [title, items] of backup) {
  s=page(title,manuscript+"Chương 2–4 và phần hỏi đáp trong khung slide.");
  if(items) rows(s,items,208,128);
  else if(title.startsWith("B6")) {
    table(s,[["Nguồn quyết định dừng","Phép đo","Thành công"],["Thị giác V4","Phát lại","5/40"],["Proprio","Phát lại","7/40"],["Hợp nhất","Phát lại","9/40"],["Hợp nhất","Vòng kín","9/40"]],72,208,1136,343,[455,360,321]);
    foot(s,"Cấu hình hợp nhất vòng kín đạt 8/20 ở T1 và 1/20 ở T3.");
  } else {
    await img(s,path.join(figures,"tai-lap-chai-cong-bo.png"),74,190,520,360,"Ảnh demo công bố");
    await img(s,path.join(figures,"tai-lap-chai-replay.png"),686,190,520,360,"Ảnh mô phỏng phát lại");
    caption(s,"Demo công bố",74,551,520);
    caption(s,"Phát lại sau khởi động",686,551,520);
    foot(s,"Trạng thái khôi phục đúng, nhưng chai nghiêng quá 90° ở bước khởi động 13.");
  }
}

await fs.mkdir(path.join(out,"renders"),{recursive:true});
for(const [i,slide] of deck.slides.items.entries()) {
  const png=await deck.export({slide,format:"png",scale:0.7});
  await fs.writeFile(path.join(out,"renders",`slide-${String(i+1).padStart(2,"0")}.png`),new Uint8Array(await png.arrayBuffer()));
}
await (await PresentationFile.exportPptx(deck)).save(path.join(out,"candidate.pptx"));
console.log(`Đã dựng ${deck.slides.items.length} slide.`);
