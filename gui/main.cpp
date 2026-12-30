#include <wx/wx.h>
#include <wx/spinctrl.h>
#include <wx/statline.h>
#include <wx/dcbuffer.h>
#include <wx/filefn.h>
#include <wx/filename.h>
#include <wx/stdpaths.h>
#include <wx/imagpng.h>
#include <wx/dnd.h>
#include <functional>
#include <array>
#include <cmath>
#include <wx/splitter.h>
#include <wx/notebook.h>
#include <wx/filepicker.h>
#include <map>
#include <cstdio>
#include <wx/timer.h>
#include <wx/utils.h>
#include <windows.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <locale>
#include <iomanip>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <limits>
#include <regex>
#include <cwctype>

namespace fs = std::filesystem;
static wxString W(const fs::path& p) { return wxString(p.wstring()); }
static fs::path P(const wxString& v) { return fs::path(v.ToStdWstring()); }
static constexpr const wchar_t* files[] = {L"anima-turbo-v1.2b-q4.gguf",L"anima-base-v1.0-q4.gguf"};
static bool isFile(const fs::path& p) { std::error_code ec; return fs::is_regular_file(p,ec); }
static bool isModelFile(const fs::path& p) {
    std::error_code ec;
    return fs::is_regular_file(p,ec)&&!ec&&fs::file_size(p,ec)>0&&!ec;
}
static std::wstring lowerExtension(const fs::path& p) {
    auto ext=p.extension().wstring();
    std::transform(ext.begin(),ext.end(),ext.begin(),[](wchar_t c){return static_cast<wchar_t>(std::towlower(c));});
    return ext;
}
static bool hasLoraModels(const fs::path& dir) {
    std::error_code ec;
    for(fs::recursive_directory_iterator it(dir,fs::directory_options::skip_permission_denied,ec),end;!ec&&it!=end;it.increment(ec)){
        auto ext=lowerExtension(it->path());
        if((ext==L".gguf"||ext==L".safetensors"||ext==L".pt"||ext==L".ckpt")&&isModelFile(it->path()))return true;
    }
    return false;
}
static wxString withoutLoraTags(const wxString& prompt) {
    static const std::wregex tags(L"<lora:([^:>]+):([^>]+)>");
    return wxString(std::regex_replace(prompt.ToStdWstring(),tags,L""));
}
static fs::path rootPath() {
    auto p=P(wxStandardPaths::Get().GetExecutablePath()).parent_path();
    for(int i=0;i<8;i++){
        if(
           (isFile(p/L"sd-cli.exe")||isFile(p/L"engine"/L"build-win-cpu"/L"bin"/L"Release"/L"sd-cli.exe")))return p;
        auto parent=p.parent_path(); if(parent==p)break;p=parent;
    }
    return {};
}
// Microsoft command-line quoting: no cmd.exe/PowerShell interpolation.
static std::wstring quote(const std::wstring& arg) {
    std::wstring out=L"\""; size_t slash=0;
    for(wchar_t c:arg){
        if(c==L'\\'){++slash;continue;}
        if(c==L'"'){out.append(slash*2+1,L'\\');out+=c;}
        else{out.append(slash,L'\\');out+=c;}
        slash=0;
    }
    out.append(slash*2,L'\\');out+=L'"';return out;
}
static bool writeUtf8(const fs::path& path,const wxString& value) {
    auto s=value.utf8_str();
    std::ofstream f(path,std::ios::binary);
    if(!f)return false;
    f.write(s.data(),static_cast<std::streamsize>(s.length()));return bool(f);
}
static std::wstring num(double value) {
    std::wostringstream s;s.imbue(std::locale::classic());s<<std::setprecision(8)<<value;return s.str();
}

class Preview : public wxPanel {
    wxImage image_;
    wxString emptyText_;
    wxBitmap scaled_;
    wxSize last_;
public:
    explicit Preview(wxWindow* parent, wxSize size=wxSize(360,300),const wxString& emptyText=wxString()):wxPanel(parent,wxID_ANY,wxDefaultPosition,size,wxBORDER_SIMPLE),emptyText_(emptyText) {
        SetBackgroundStyle(wxBG_STYLE_PAINT);
        Bind(wxEVT_PAINT,&Preview::paint,this);
        Bind(wxEVT_SIZE,[this](wxSizeEvent& e){last_=wxSize();Refresh(false);e.Skip();});
    }
    bool load(const fs::path& path) {
        wxImage next;
        if(!next.LoadFile(W(path),wxBITMAP_TYPE_ANY)||!next.IsOk())return false;
        image_=std::move(next);scaled_=wxBitmap();last_=wxSize();Refresh(false);return true;
    }
    void clear(){image_=wxImage();scaled_=wxBitmap();last_=wxSize();Refresh(false);}
    bool valid() const{return image_.IsOk();}
    wxSize dimensions() const{return valid()?wxSize(image_.GetWidth(),image_.GetHeight()):wxSize();}
private:
    void paint(wxPaintEvent&) {
        wxAutoBufferedPaintDC dc(this);
        dc.SetBackground(wxBrush(wxColour(24,31,43)));dc.Clear();
        const auto sz=GetClientSize();
        if(!image_.IsOk()){
            dc.SetTextForeground(wxColour(175,187,203));
            const wxString& s=emptyText_;
            auto t=dc.GetTextExtent(s);
            dc.DrawText(s,(sz.x-t.x)/2,(sz.y-t.y)/2);return;
        }
        if(sz.x<=0||sz.y<=0)return;
        if(!scaled_.IsOk()||last_!=sz){
            double scale=std::min(double(std::max(1,sz.x-16))/image_.GetWidth(),double(std::max(1,sz.y-16))/image_.GetHeight());
            int w=std::max(1,int(image_.GetWidth()*scale)),h=std::max(1,int(image_.GetHeight()*scale));
            scaled_=wxBitmap(image_.Scale(w,h,wxIMAGE_QUALITY_HIGH));last_=sz;
        }
        dc.DrawBitmap(scaled_,(sz.x-scaled_.GetWidth())/2,(sz.y-scaled_.GetHeight())/2,false);
    }
};

class ImageDrop : public wxFileDropTarget {
    std::function<bool(const wxArrayString&)> accept_;
public:
    explicit ImageDrop(std::function<bool(const wxArrayString&)> fn):accept_(std::move(fn)){}
    bool OnDropFiles(wxCoord,wxCoord,const wxArrayString& paths) override{return accept_(paths);}
};

class MainFrame:public wxFrame {
    fs::path root_,cli_,output_,log_,runDir_,resultDir_,saveDir_;
    wxDirPickerCtrl* saveFolder_{};
    bool debugOutput_=false;
    bool snapAvailable_=false, llAvailable_=false, loraAvailable_=false;
    wxChoice *model_{}, *scheduler_{}, *snapMode_{}, *llModel_{};
    wxPanel *inputPanel_{}, *settingsPage_{}, *snapSection_{}, *llSection_{}, *maskFields_{};
    wxCheckBox *snapEnabled_{},*snapCache_{},*llEnabled_{},*logToggle_{},*mixTwo_{};
    wxFilePickerCtrl *control_{},*mask_{};
    wxSpinCtrlDouble *snapStrength_{},*snapMP_{},*llStrength_{},*denoise_{},*mixFidelity_{};
    wxSpinCtrl* threads_{};
    wxStaticText *pageInfo_{};
    wxNotebook* promptTabs_{};
    Preview *controlPreview_{},*maskPreview_{};
    wxButton *prevRefs_{},*nextRefs_{},*addRef_{};
    std::vector<fs::path> llFiles_;
    struct RefEntry{wxString path;int role;double weight;};
    struct RefCard{
        wxPanel* panel{};Preview* preview{};wxStaticText* title{};
        wxButton *pick{},*remove{};wxChoice* role{};wxSpinCtrlDouble* weight{};
        wxString loaded;
    };
    std::array<RefCard,2> cards_;
    std::vector<RefEntry> refEntries_;
    size_t refPage_=0;
    bool updatingMix_=false;
    static constexpr const wchar_t* mixRoleCodes[]={L"char",L"cs",L"style"};
    bool validImage(const wxString& path){wxImage im;return isFile(P(path))&&im.LoadFile(path)&&im.IsOk();}
    void appendRef(const wxString& path){
        for(const auto& r:refEntries_)if(r.path==path)return;
        refEntries_.push_back({path,refEntries_.empty()?0:2,1.0});
    }
    wxString referencePath(unsigned i) const{return refEntries_[i].path;}
    void refreshCards(){
        refPage_=std::min(refPage_,refEntries_.size()/2);
        if(refPage_>0&&refPage_*2==refEntries_.size())--refPage_;
        updatingMix_=true;
        for(size_t c=0;c<cards_.size();++c){
            auto& card=cards_[c];size_t i=refPage_*2+c;
            bool good=i<refEntries_.size();
            card.title->SetLabel(wxString::Format("Artwork %u",unsigned(i+1)));
            wxString path=good?refEntries_[i].path:wxString();
            if(path!=card.loaded){card.loaded=path;if(path.empty()||!card.preview->load(P(path)))card.preview->clear();}
            card.preview->SetToolTip(good?path:J(u8"クリックまたは画像をドロップ"));
            card.pick->SetLabel(good?J(u8"変更..."):J(u8"+ 画像を追加"));
            card.remove->Enable(good);
            card.role->Enable(good&&mixMode());card.weight->Enable(good&&mixMode());
            card.role->SetSelection(good?refEntries_[i].role:2);
            card.weight->SetValue(good?refEntries_[i].weight:1.);
        }
        prevRefs_->Enable(refPage_>0);nextRefs_->Enable((refPage_+1)*2<refEntries_.size());
        pageInfo_->SetLabel(wxString::Format(J(u8"%u 枚  |  %u / %u ページ"),unsigned(refEntries_.size()),unsigned(refPage_+1),unsigned(std::max<size_t>(1,(refEntries_.size()+1)/2))));
        updatingMix_=false;
    }
    void pickRef(size_t c,bool many){
        if(process_||!snapAvailable_)return;
        wxFileDialog d(this,J(u8"SnapRef参照画像を開く"),"","","Image files (*.png;*.jpg;*.jpeg;*.bmp)|*.png;*.jpg;*.jpeg;*.bmp|All files|*.*",wxFD_OPEN|wxFD_FILE_MUST_EXIST|(many?wxFD_MULTIPLE:0));
        if(d.ShowModal()!=wxID_OK)return;
        wxArrayString paths;d.GetPaths(paths);acceptRefs(c,paths,many);
    }
    bool acceptRefs(size_t c,const wxArrayString& paths,bool many){
        if(process_||!snapAvailable_||paths.empty())return false;
        for(const auto& path:paths)if(!validImage(path)){wxMessageBox(J(u8"画像を読み込めません: ")+path,"SnapRef",wxOK|wxICON_ERROR,this);return false;}
        size_t i=refPage_*2+c;
        if(!many&&i<refEntries_.size()){refEntries_[i].path=paths[0];for(size_t j=1;j<paths.size();++j)appendRef(paths[j]);}
        else {for(const auto& path:paths)appendRef(path);if(!refEntries_.empty())refPage_=(refEntries_.size()-1)/2;}
        snapEnabled_->SetValue(true);updateControls();return true;
    }
    void saveCard(size_t c){
        if(updatingMix_||!mixMode())return;
        size_t i=refPage_*2+c;if(i>=refEntries_.size())return;
        refEntries_[i].role=std::max(0,cards_[c].role->GetSelection());refEntries_[i].weight=cards_[c].weight->GetValue();
    }
    wxString smokeMode_;
    std::wstring childEnvironment_;
    static wxString J(const char* s){return wxString::FromUTF8(s);}
    bool inpaint() const {
        int i=llModel_->GetSelection();
        return i>=0 && size_t(i)<llFiles_.size() && llFiles_[i].filename().wstring().find(L"inpainting")!=std::wstring::npos;
    }
    void chooseLL(const wchar_t* filename){
        for(size_t i=0;i<llFiles_.size();++i)if(llFiles_[i].filename()==filename){llModel_->SetSelection(int(i));break;}
    }
    void refreshImage(wxFilePickerCtrl* picker, Preview* preview) {
        if(picker->GetPath().empty()||!preview->load(P(picker->GetPath())))preview->clear();
        preview->SetToolTip(picker->GetPath());
    }
    static constexpr const wchar_t* snapModes[]={L"cs",L"char",L"style",L"duo",L"char_duo",L"mix"};
    bool duoMode()const{return snapMode_->GetSelection()==3||snapMode_->GetSelection()==4;}
    bool mixMode()const{return snapMode_&&snapMode_->GetSelection()==5;}
    void updateControls(){
        if(!snapAvailable_)snapEnabled_->SetValue(false);
        if(!llAvailable_)llEnabled_->SetValue(false);
        refreshCards();
        snapSection_->Enable(snapAvailable_);
        llSection_->Enable(llAvailable_);
        snapStrength_->Enable(!mixMode());mixFidelity_->Enable(mixMode());mixTwo_->Enable(mixMode());
        maskFields_->Show(inpaint());
        llSection_->Layout();snapSection_->Layout();inputPanel_->Layout();

    }
    void revealInput(int section){
        if(section==0){promptTabs_->SetSelection(0);prompt_->SetFocus();}
        else if(section==1)snapEnabled_->SetFocus();
        else llEnabled_->SetFocus();
    }
    void editPrompt(wxTextCtrl* ctrl,const wxString& title){
        wxDialog d(this,wxID_ANY,title,wxDefaultPosition,FromDIP(wxSize(720,440)),wxDEFAULT_DIALOG_STYLE|wxRESIZE_BORDER);
        auto* s=new wxBoxSizer(wxVERTICAL);
        auto* t=new wxTextCtrl(&d,wxID_ANY,ctrl->GetValue(),wxDefaultPosition,wxDefaultSize,wxTE_MULTILINE);
        s->Add(t,1,wxEXPAND|wxALL,12);s->Add(d.CreateButtonSizer(wxOK|wxCANCEL),0,wxEXPAND|wxALL,12);d.SetSizer(s);
        if(d.ShowModal()==wxID_OK)ctrl->SetValue(t->GetValue());
    }
    // Per-child environment: preserve the parent's environment; don't alter global settings.
    bool prepareEnvironment(const fs::path& cache,bool enabled){
        struct Keys{bool operator()(const std::wstring& a,const std::wstring& b)const{return _wcsicmp(a.c_str(),b.c_str())<0;}};
        std::map<std::wstring,std::wstring,Keys> entries;
        LPWCH b=GetEnvironmentStringsW();if(!b)return false;
        for(const wchar_t* q=b;*q;q+=wcslen(q)+1){
            std::wstring line(q);auto eq=line.find(L'=',line[0]==L'='?1:0);
            if(eq==std::wstring::npos)continue;
            auto key=line.substr(0,eq);
            if(_wcsicmp(key.c_str(),L"SD_SNAPREF_CACHE")==0)continue;
            entries.emplace(key,line.substr(eq+1));
        }
        FreeEnvironmentStringsW(b);
        if(enabled)entries[L"SD_SNAPREF_CACHE"]=cache.wstring();
        childEnvironment_.clear();
        for(auto& e:entries){childEnvironment_+=e.first+L"="+e.second;childEnvironment_+=L'\0';}
        childEnvironment_+=L'\0';return true;
    }
    wxTextCtrl *prompt_{},*negative_{},*seed_{},*logs_{};
    wxSpinCtrl *width_{},*height_{},*steps_{};
    wxSpinCtrlDouble* cfg_{};
    wxCheckBox* hiresEnabled_{};
    wxStaticText* hiresSize_{};
    int samplingPass_=0;
    bool runningHires_=false;
    void refreshHires(){
        if(!hiresEnabled_)return;
        bool on=hiresEnabled_->GetValue();
        hiresSize_->SetLabel(on?wxString::Format(J(u8"出力: %d x %d"),width_->GetValue()*2,height_->GetValue()*2):wxString());
        settingsPage_->Layout();
    }
    wxButton *generate_{},*cancel_{},*open_{};
    wxStaticText *status_{},*result_{};
    wxGauge* gauge_{};
    Preview* preview_{};
    wxTimer timer_;
    HANDLE process_=nullptr;
    bool smoke_=false,cancelled_=false;
    std::chrono::steady_clock::time_point start_;
    std::uintmax_t offset_=0;
    int sampled_=0,samplingTotal_=0;
    bool sampling_=false,decoding_=false;
    std::string progressTail_;
    int* smokeExit_;
public:
    MainFrame(const wxString& mode,int* smokeExit,bool debugOutput):wxFrame(nullptr,wxID_ANY,"anima-cpu-win",wxDefaultPosition,wxSize(1360,840)),smokeMode_(mode),timer_(this),smoke_(!mode.empty()),smokeExit_(smokeExit){
        debugOutput_=debugOutput;
        root_=rootPath();
        if(!root_.empty()){
            cli_=root_/L"sd-cli.exe";
            if(!isFile(cli_))cli_=root_/L"engine"/L"build-win-cpu"/L"bin"/L"Release"/L"sd-cli.exe";
        }
        if(!root_.empty()){
            const auto models=root_/L"models-win";
            snapAvailable_=isModelFile(models/L"snapref_v3.safetensors");
            loraAvailable_=hasLoraModels(models/L"loras");
        }
        buildUI();
        Bind(wxEVT_TIMER,&MainFrame::tick,this);
        Bind(wxEVT_CLOSE_WINDOW,&MainFrame::onClose,this);
        if(smokeMode_=="optional-models"){
            CallAfter([this]{
                const bool se=snapSection_->IsEnabled()&&snapEnabled_->IsEnabled();
                const bool le=llSection_->IsEnabled()&&llEnabled_->IsEnabled();
                const bool ok=!root_.empty()&&se==snapAvailable_&&le==llAvailable_
                    &&!snapEnabled_->GetValue()&&!llEnabled_->GetValue()&&generate_->IsEnabled()
                    &&(!loraAvailable_?withoutLoraTags("cat <lora:missing:1>")=="cat ":true);
                wxString info=wxString::Format("snapref=%d enabled=%d\nlllite=%d enabled=%d\nlora=%d\ngenerate=%d",
                    int(snapAvailable_),int(se),int(llAvailable_),int(le),int(loraAvailable_),int(generate_->IsEnabled()));
                writeSmoke(ok,info);*smokeExit_=ok?0:1;Destroy();
            });
        }else if(smokeMode_=="layout"){
            CallAfter([this]{layoutCheck();});
        }else if(smoke_)CallAfter([this]{
            model_->SetSelection(0);preset();
            prompt_->SetValue("adult woman, fully clothed, garden, flowers, anime illustration");
            negative_->SetValue("blurry, low quality");
            width_->SetValue(512);height_->SetValue(512);steps_->SetValue(4);cfg_->SetValue(1);seed_->SetValue("42");
            prompt_->SetValue("cute orange tabby cat, sitting, front view, simple white background, anime illustration");
            // A base-only distribution must ignore stale LoRA tags in pasted prompts.
            if(smokeMode_=="basic"&&!loraAvailable_)prompt_->AppendText("<lora:missing-test-adapter:1.0>");
            auto data=root_/L"test-win"/L"lllite";
            if(smokeMode_=="combined"||smokeMode_=="snapref"||smokeMode_=="snapref-multi"||smokeMode_=="snapref-style"||smokeMode_=="snapref-duo"||smokeMode_=="snapref-char-duo"||smokeMode_=="snapref-duo-cfg"){
                snapEnabled_->SetValue(true);appendRef(W(data/L"base_turbo_lllite.png"));
                snapMode_->SetSelection(1);snapCache_->SetValue(false);
                if(smokeMode_=="snapref-multi"){
                    appendRef(W(data/L"base_turbo_inpaint.png"));
                    snapMode_->SetSelection(0);snapCache_->SetValue(true);
                }
                if(smokeMode_=="snapref-style"){
                    snapMode_->SetSelection(2);
                    prompt_->SetValue("red fox, sitting, forest background, anime illustration");
                }
                if(smokeMode_=="snapref-duo"||smokeMode_=="snapref-char-duo"||smokeMode_=="snapref-duo-cfg"){
                    appendRef(W(root_/L"outputs-win"/L"gui-20261229-134642-23556"/L"image.png"));
                    snapMode_->SetSelection(smokeMode_=="snapref-char-duo"?4:3);
                    prompt_->SetValue("adult woman in a garden with a cute orange tabby cat, two characters, fully clothed, anime illustration");
                    if(smokeMode_=="snapref-duo-cfg"){
                        model_->SetSelection(1);preset();steps_->SetValue(2);cfg_->SetValue(4);
                    }
                }
                updateControls();
            }
            if(smokeMode_=="snapref-mix"||smokeMode_=="snapref-mix-cfg"||smokeMode_=="snapref-mix-duo"||smokeMode_=="snapref-mix-zero"||smokeMode_=="input-combined"){
                snapEnabled_->SetValue(true);snapMode_->SetSelection(5);snapCache_->SetValue(false);
                // Character from the prior safe adult portrait, style from the synthetic cat.
                appendRef(W(root_/L"outputs-win"/L"gui-20261229-134642-23556"/L"image.png"));
                appendRef(W(data/L"base_turbo_lllite.png"));refEntries_[0].role=0;refEntries_[1].role=2;
                refEntries_[0].weight=1.0;refEntries_[1].weight=0.85;
                prompt_->SetValue("adult woman, fully clothed, standing in a garden, flowers, anime illustration");
                if(smokeMode_=="snapref-mix-cfg"){model_->SetSelection(1);preset();steps_->SetValue(2);cfg_->SetValue(4);mixFidelity_->SetValue(0.5);}
                if(smokeMode_=="snapref-mix-duo"){
                    appendRef(W(data/L"base_turbo_inpaint.png"));refEntries_[2].role=0;refEntries_[2].weight=1.0;
                    mixTwo_->SetValue(true);prompt_->SetValue("adult woman, fully clothed, with cute orange cat, two characters, garden, anime illustration");
                }
                if(smokeMode_=="snapref-mix-zero"){refEntries_[0].weight=0;refEntries_[1].weight=0;steps_->SetValue(2);}
                updateControls();
            }
            if(smokeMode_=="combined"||smokeMode_=="lllite"||smokeMode_=="inpaint"||smokeMode_=="input-combined"){
                llEnabled_->SetValue(true);chooseLL(L"anima-lllite-any-test-like-v2.safetensors");
                control_->SetPath(W(data/L"control-cat.png"));
                if(smokeMode_=="inpaint"){
                    model_->SetSelection(1);preset();steps_->SetValue(6);cfg_->SetValue(1);scheduler_->SetSelection(0);
                    chooseLL(L"anima-lllite-inpainting-v2.safetensors");
                    control_->SetPath(W(data/L"base_turbo_lllite.png"));mask_->SetPath(W(data/L"mask.png"));
                    prompt_->SetValue("cute orange tabby cat, blue eyes, simple white background, anime illustration <lora:Turbo-ANIMA-mix:1.0>");
                    denoise_->SetValue(0.8);refreshImage(mask_,maskPreview_);
                }
                refreshImage(control_,controlPreview_);
            }
            if(smokeMode_=="input-combined"){width_->SetValue(384);height_->SetValue(384);steps_->SetValue(2);snapMP_->SetValue(.10);}
            if(smokeMode_=="hires"||smokeMode_=="hires-snapref"){
                width_->SetValue(smokeMode_=="hires"?512:256);height_->SetValue(smokeMode_=="hires"?512:256);steps_->SetValue(4);
                hiresEnabled_->SetValue(true);
                if(smokeMode_=="hires-snapref"){
                    snapEnabled_->SetValue(true);appendRef(W(data/L"base_turbo_lllite.png"));snapMode_->SetSelection(1);snapMP_->SetValue(.10);snapCache_->SetValue(false);
                }
                refreshHires();
            }
            updateControls();start();
        });
    }
    ~MainFrame() override{if(process_){TerminateProcess(process_,1);CloseHandle(process_);}}
private:
    void label(wxSizer* s,wxWindow* p,const wxString& text){s->Add(new wxStaticText(p,wxID_ANY,text),0,wxBOTTOM,5);}
    wxStaticText* heading(wxWindow* p,const wxString& text,int extra=1){
        auto* h=new wxStaticText(p,wxID_ANY,text);auto f=h->GetFont();f.MakeBold();f.SetPointSize(f.GetPointSize()+extra);h->SetFont(f);return h;
    }
    wxFlexGridSizer* grid(){auto* g=new wxFlexGridSizer(2,8,12);g->AddGrowableCol(1);return g;}
    void field(wxFlexGridSizer* g,wxWindow* p,const wxString& name,wxWindow* w){
        g->Add(new wxStaticText(p,wxID_ANY,name),0,wxALIGN_CENTER_VERTICAL);g->Add(w,1,wxEXPAND);
    }
    wxSpinCtrl* spin(wxWindow* p,int v,int lo,int hi){return new wxSpinCtrl(p,wxID_ANY,"",wxDefaultPosition,wxDefaultSize,wxSP_ARROW_KEYS,lo,hi,v);}
    wxSpinCtrlDouble* decimal(wxWindow* p,double v,double lo,double hi,double step){
        auto* d=new wxSpinCtrlDouble(p,wxID_ANY,"",wxDefaultPosition,wxDefaultSize,wxSP_ARROW_KEYS,lo,hi,v,step);d->SetDigits(2);return d;
    }
    void buildUI(){
        SetMinSize(FromDIP(wxSize(1200,760)));
        auto* panel=new wxPanel(this);auto* outer=new wxBoxSizer(wxVERTICAL);
        auto* workspace=new wxBoxSizer(wxHORIZONTAL);
        inputPanel_=new wxPanel(panel);auto* left=new wxBoxSizer(wxVERTICAL);
        promptTabs_=new wxNotebook(inputPanel_,wxID_ANY,wxDefaultPosition,FromDIP(wxSize(-1,166)));
        promptTabs_->SetMinSize(FromDIP(wxSize(-1,166)));
        auto makePrompt=[&](const wxString& title,const wxString& value,wxTextCtrl*& target){
            auto* page=new wxPanel(promptTabs_);auto* row=new wxBoxSizer(wxHORIZONTAL);
            target=new wxTextCtrl(page,wxID_ANY,value,wxDefaultPosition,FromDIP(wxSize(180,128)),wxTE_MULTILINE);
            row->Add(target,1,wxEXPAND|wxALL,4);
            auto* edit=new wxButton(page,wxID_ANY,J(u8"拡大編集"),wxDefaultPosition,FromDIP(wxSize(78,24)));
            row->Add(edit,0,wxTOP|wxRIGHT,4);
            page->SetSizer(row);promptTabs_->AddPage(page,title);
            auto* ctrl=target;edit->Bind(wxEVT_BUTTON,[this,ctrl,title](wxCommandEvent&){editPrompt(ctrl,title);});
        };
        makePrompt(J(u8"ポジティブ"),"",prompt_);
        makePrompt(J(u8"ネガティブ"),"",negative_);
        if(!loraAvailable_){
            prompt_->SetToolTip(J(u8"LoRA 未導入。LoRAタグは生成時に無効です。"));
            negative_->SetToolTip(J(u8"LoRA 未導入。"));
        }
        left->Add(promptTabs_,0,wxEXPAND|wxLEFT|wxRIGHT|wxBOTTOM,8);
        auto* images=new wxBoxSizer(wxHORIZONTAL);
        snapSection_=new wxPanel(inputPanel_,wxID_ANY,wxDefaultPosition,wxDefaultSize,wxBORDER_SIMPLE);
        auto* snap=snapSection_;auto* ss=new wxBoxSizer(wxVERTICAL);
        auto* sh=new wxBoxSizer(wxHORIZONTAL);sh->Add(heading(snap,"SnapRef",2),0,wxALIGN_CENTER_VERTICAL);sh->AddStretchSpacer();
        snapEnabled_=new wxCheckBox(snap,wxID_ANY,J(snapAvailable_?u8"使用":u8"未導入"));sh->Add(snapEnabled_,0,wxALIGN_CENTER_VERTICAL);
        ss->Add(sh,0,wxEXPAND|wxALL,8);
        snapMode_=new wxChoice(snap,wxID_ANY);
        for(const auto& mode:{L"Character & Style",L"Character",L"Style",L"Two characters + Style",L"Two characters",L"Mix"})snapMode_->Append(mode);
        snapMode_->SetSelection(0);
        ss->Add(snapMode_,0,wxEXPAND|wxLEFT|wxRIGHT|wxBOTTOM,8);
        auto* gallery=new wxBoxSizer(wxHORIZONTAL);
        for(size_t c=0;c<cards_.size();++c){
            auto& card=cards_[c];card.panel=new wxPanel(snap);auto* cs=new wxBoxSizer(wxVERTICAL);
            auto* h=new wxBoxSizer(wxHORIZONTAL);
            card.title=heading(card.panel,"Artwork",0);h->Add(card.title,0,wxALIGN_CENTER_VERTICAL);h->AddStretchSpacer();
            card.remove=new wxButton(card.panel,wxID_ANY,J(u8"削除"),wxDefaultPosition,FromDIP(wxSize(50,25)));
            h->Add(card.remove,0);cs->Add(h,0,wxEXPAND|wxBOTTOM,3);
            card.preview=new Preview(card.panel,FromDIP(wxSize(100,100)),J(u8"+ 画像"));
            cs->Add(card.preview,1,wxEXPAND|wxBOTTOM,4);
            card.pick=new wxButton(card.panel,wxID_ANY,J(u8"+ 画像を追加"));cs->Add(card.pick,0,wxEXPAND|wxBOTTOM,5);
            card.role=new wxChoice(card.panel,wxID_ANY);card.role->Append("Char");card.role->Append("C&S");card.role->Append("Style");
            auto* w=new wxBoxSizer(wxHORIZONTAL);card.role->SetMinSize(FromDIP(wxSize(62,-1)));w->Add(card.role,1,wxRIGHT|wxEXPAND,4);
            auto* strengthLabel=new wxStaticText(card.panel,wxID_ANY,"Strength");w->Add(strengthLabel,0,wxALIGN_CENTER_VERTICAL|wxRIGHT,4);
            card.weight=decimal(card.panel,1,0,2,.05);card.weight->SetMinSize(FromDIP(wxSize(65,-1)));w->Add(card.weight,1,wxEXPAND);
            cs->Add(w,0,wxEXPAND);card.panel->SetSizer(cs);gallery->Add(card.panel,1,wxEXPAND|wxALL,4);
            card.preview->SetCursor(wxCursor(wxCURSOR_HAND));
            card.preview->Bind(wxEVT_LEFT_UP,[this,c](wxMouseEvent&){pickRef(c,false);});
            card.preview->SetDropTarget(new ImageDrop([this,c](const wxArrayString& p){return acceptRefs(c,p,false);}));
            card.pick->Bind(wxEVT_BUTTON,[this,c](wxCommandEvent&){pickRef(c,false);});
            card.remove->Bind(wxEVT_BUTTON,[this,c](wxCommandEvent&){size_t i=refPage_*2+c;if(i<refEntries_.size())refEntries_.erase(refEntries_.begin()+i);updateControls();});
            card.role->Bind(wxEVT_CHOICE,[this,c](wxCommandEvent&){saveCard(c);});
            card.weight->Bind(wxEVT_SPINCTRLDOUBLE,[this,c](wxSpinDoubleEvent&){saveCard(c);});
            card.weight->Bind(wxEVT_TEXT,[this,c](wxCommandEvent&){saveCard(c);});
        }
        ss->Add(gallery,1,wxEXPAND|wxLEFT|wxRIGHT,4);
        auto* pages=new wxBoxSizer(wxHORIZONTAL);
        prevRefs_=new wxButton(snap,wxID_ANY,"<",wxDefaultPosition,FromDIP(wxSize(30,26)));
        nextRefs_=new wxButton(snap,wxID_ANY,">",wxDefaultPosition,FromDIP(wxSize(30,26)));
        pageInfo_=new wxStaticText(snap,wxID_ANY,"");addRef_=new wxButton(snap,wxID_ANY,J(u8"+ 複数追加"));
        pages->Add(prevRefs_,0,wxRIGHT,4);pages->Add(pageInfo_,1,wxALIGN_CENTER_VERTICAL);pages->Add(nextRefs_,0,wxRIGHT,5);pages->Add(addRef_,0);
        ss->Add(pages,0,wxEXPAND|wxALL,8);
        prevRefs_->Bind(wxEVT_BUTTON,[this](wxCommandEvent&){if(refPage_>0)--refPage_;refreshCards();});
        nextRefs_->Bind(wxEVT_BUTTON,[this](wxCommandEvent&){if((refPage_+1)*2<refEntries_.size())++refPage_;refreshCards();});
        addRef_->Bind(wxEVT_BUTTON,[this](wxCommandEvent&){pickRef(0,true);});
        ss->Add(new wxStaticLine(snap),0,wxEXPAND|wxLEFT|wxRIGHT,8);
        auto* opts=new wxBoxSizer(wxHORIZONTAL);
        snapStrength_=decimal(snap,1,0,2,.05);snapMP_=decimal(snap,.25,.01,4,.05);mixFidelity_=decimal(snap,1,0,1,.05);
        auto addOpt=[&](const wxString& name,wxSpinCtrlDouble* val){
            auto* col=new wxBoxSizer(wxVERTICAL);val->SetMinSize(FromDIP(wxSize(70,-1)));
            col->Add(new wxStaticText(snap,wxID_ANY,name),0,wxBOTTOM,3);col->Add(val,0,wxEXPAND);
            opts->Add(col,1,wxEXPAND|wxRIGHT,6);
        };
        addOpt(J(u8"共通 Strength"),snapStrength_);addOpt("Fidelity (Mix)",mixFidelity_);addOpt(J(u8"参照解像度 (MP)"),snapMP_);
        ss->Add(opts,0,wxEXPAND|wxALL,8);
        auto* flags=new wxBoxSizer(wxHORIZONTAL);
        mixTwo_=new wxCheckBox(snap,wxID_ANY,"Two characters");snapCache_=new wxCheckBox(snap,wxID_ANY,J(u8"キャッシュ"));snapCache_->SetValue(true);
        flags->Add(mixTwo_,0,wxRIGHT,10);flags->Add(snapCache_,0);ss->Add(flags,0,wxLEFT|wxRIGHT|wxBOTTOM,8);
        snap->SetSizer(ss);images->Add(snap,3,wxEXPAND|wxRIGHT,6);
        snapMode_->Bind(wxEVT_CHOICE,[this](wxCommandEvent&){updateControls();});
        snapEnabled_->Bind(wxEVT_CHECKBOX,[this](wxCommandEvent&){updateControls();});
        llSection_=new wxPanel(inputPanel_,wxID_ANY,wxDefaultPosition,wxDefaultSize,wxBORDER_SIMPLE);
        auto* ll=llSection_;auto* ls=new wxBoxSizer(wxVERTICAL);
        auto* lh=new wxBoxSizer(wxHORIZONTAL);lh->Add(heading(ll,"LLLite",2),0,wxALIGN_CENTER_VERTICAL);lh->AddStretchSpacer();
        llEnabled_=new wxCheckBox(ll,wxID_ANY,J(u8"使用"));lh->Add(llEnabled_,0,wxALIGN_CENTER_VERTICAL);ls->Add(lh,0,wxEXPAND|wxALL,8);
        llModel_=new wxChoice(ll,wxID_ANY);
        std::error_code ec;auto dir=root_/L"models-win"/L"lllite";
        for(fs::directory_iterator it(dir,ec),end;!ec&&it!=end;it.increment(ec)){
            if(lowerExtension(it->path())==L".safetensors"&&isModelFile(it->path()))llFiles_.push_back(it->path());
        }
        llAvailable_=!llFiles_.empty();
        if(!llAvailable_)llEnabled_->SetLabel(J(u8"未導入"));
        std::sort(llFiles_.begin(),llFiles_.end());
        for(const auto& f:llFiles_){auto n=W(f.filename());n.Replace("anima-lllite-","");n.Replace(".safetensors","");llModel_->Append(n);}
        if(!llFiles_.empty())llModel_->SetSelection(0);
        ls->Add(llModel_,0,wxEXPAND|wxLEFT|wxRIGHT|wxBOTTOM,8);
        const wxString wildcard="Image files (*.png;*.jpg;*.jpeg;*.bmp)|*.png;*.jpg;*.jpeg;*.bmp|All files|*.*";
        auto* controlArea=new wxPanel(ll);auto* ca=new wxBoxSizer(wxVERTICAL);
        ca->Add(heading(controlArea,J(u8"制御画像 / 元画像"),0),0,wxBOTTOM,4);
        controlPreview_=new Preview(controlArea,FromDIP(wxSize(100,85)),J(u8"+ 画像"));
        ca->Add(controlPreview_,1,wxEXPAND|wxBOTTOM,4);
        control_=new wxFilePickerCtrl(controlArea,wxID_ANY,"",J(u8"制御画像を選択"),wildcard,wxDefaultPosition,wxDefaultSize,wxFLP_OPEN|wxFLP_FILE_MUST_EXIST);
        control_->GetPickerCtrl()->SetLabel(J(u8"画像を選択..."));ca->Add(control_,0,wxEXPAND);
        controlArea->SetSizer(ca);ls->Add(controlArea,1,wxEXPAND|wxLEFT|wxRIGHT|wxBOTTOM,8);
        auto* lg=grid();llStrength_=decimal(ll,1,-10,10,.1);field(lg,ll,"Strength",llStrength_);ls->Add(lg,0,wxEXPAND|wxLEFT|wxRIGHT|wxBOTTOM,8);
        maskFields_=new wxPanel(ll);auto* mf=new wxBoxSizer(wxVERTICAL);
        mf->Add(heading(maskFields_,J(u8"マスク（白=編集）"),0),0,wxBOTTOM,4);
        maskPreview_=new Preview(maskFields_,FromDIP(wxSize(100,70)),J(u8"+ マスク"));
        mf->Add(maskPreview_,1,wxEXPAND|wxBOTTOM,4);
        mask_=new wxFilePickerCtrl(maskFields_,wxID_ANY,"",J(u8"マスク画像を選択"),wildcard,wxDefaultPosition,wxDefaultSize,wxFLP_OPEN|wxFLP_FILE_MUST_EXIST);
        mask_->GetPickerCtrl()->SetLabel(J(u8"マスクを選択..."));mf->Add(mask_,0,wxEXPAND|wxBOTTOM,4);
        auto* mg=grid();denoise_=decimal(maskFields_,.75,0,1,.05);field(mg,maskFields_,J(u8"再生成強度"),denoise_);mf->Add(mg,0,wxEXPAND);
        maskFields_->SetSizer(mf);ls->Add(maskFields_,1,wxEXPAND|wxLEFT|wxRIGHT|wxBOTTOM,8);
        ll->SetSizer(ls);images->Add(ll,2,wxEXPAND);
        auto wireImage=[this](wxFilePickerCtrl* picker,Preview* preview){
            auto set=[this,picker,preview](const wxString& path){if(process_||!llAvailable_||!validImage(path))return false;picker->SetPath(path);refreshImage(picker,preview);llEnabled_->SetValue(true);updateControls();return true;};
            preview->SetCursor(wxCursor(wxCURSOR_HAND));
            preview->SetDropTarget(new ImageDrop([set](const wxArrayString& p){return p.size()==1&&set(p[0]);}));
            preview->Bind(wxEVT_LEFT_UP,[this,set](wxMouseEvent&){wxFileDialog d(this,J(u8"画像を選択"),"","","Image files (*.png;*.jpg;*.jpeg;*.bmp)|*.png;*.jpg;*.jpeg;*.bmp|All files|*.*",wxFD_OPEN|wxFD_FILE_MUST_EXIST);if(d.ShowModal()==wxID_OK)set(d.GetPath());});
            picker->Bind(wxEVT_FILEPICKER_CHANGED,[this,picker,preview](wxFileDirPickerEvent&){refreshImage(picker,preview);if(!picker->GetPath().empty())llEnabled_->SetValue(true);updateControls();});
        };
        wireImage(control_,controlPreview_);wireImage(mask_,maskPreview_);
        llModel_->Bind(wxEVT_CHOICE,[this](wxCommandEvent&){updateControls();});llEnabled_->Bind(wxEVT_CHECKBOX,[this](wxCommandEvent&){updateControls();});
        left->Add(images,1,wxEXPAND|wxLEFT|wxRIGHT|wxBOTTOM,8);inputPanel_->SetSizer(left);
        workspace->Add(inputPanel_,2,wxEXPAND);
        auto* rightPanel=new wxPanel(panel);auto* right=new wxBoxSizer(wxVERTICAL);
        settingsPage_=new wxPanel(rightPanel,wxID_ANY,wxDefaultPosition,wxDefaultSize,wxBORDER_SIMPLE);
        auto* st=new wxBoxSizer(wxVERTICAL);
        st->Add(heading(settingsPage_,J(u8"生成設定"),1),0,wxLEFT|wxRIGHT|wxTOP,8);
        model_=new wxChoice(settingsPage_,wxID_ANY);model_->Append("Anima Turbo v1.2b");model_->Append("Anima Base v1.0");model_->SetSelection(0);
        model_->Bind(wxEVT_CHOICE,[this](wxCommandEvent&){preset();});st->Add(model_,0,wxEXPAND|wxALL,8);
        width_=spin(settingsPage_,512,16,32768);height_=spin(settingsPage_,512,16,32768);
        steps_=spin(settingsPage_,4,1,10000);cfg_=decimal(settingsPage_,1,0,100,.1);threads_=spin(settingsPage_,4,1,128);
        seed_=new wxTextCtrl(settingsPage_,wxID_ANY,"42");seed_->SetToolTip(J(u8"-1でランダム"));
        scheduler_=new wxChoice(settingsPage_,wxID_ANY);scheduler_->Append("beta");scheduler_->Append("simple");scheduler_->SetSelection(0);
        auto* g=new wxFlexGridSizer(4,4,6);g->AddGrowableCol(1);g->AddGrowableCol(3);
        for(wxWindow* w:{static_cast<wxWindow*>(width_),static_cast<wxWindow*>(height_),static_cast<wxWindow*>(steps_),static_cast<wxWindow*>(cfg_),static_cast<wxWindow*>(seed_),static_cast<wxWindow*>(threads_),static_cast<wxWindow*>(scheduler_)})w->SetMinSize(FromDIP(wxSize(55,-1)));
        field(g,settingsPage_,"W",width_);field(g,settingsPage_,"H",height_);field(g,settingsPage_,"STEP",steps_);field(g,settingsPage_,"CFG",cfg_);
        field(g,settingsPage_,"SEED",seed_);field(g,settingsPage_,"CPU",threads_);field(g,settingsPage_,"Scheduler",scheduler_);
        st->Add(g,0,wxEXPAND|wxLEFT|wxRIGHT|wxBOTTOM,8);
        st->Add(new wxStaticLine(settingsPage_),0,wxEXPAND|wxLEFT|wxRIGHT,8);
        auto* hr=new wxBoxSizer(wxHORIZONTAL);
        hiresEnabled_=new wxCheckBox(settingsPage_,wxID_ANY,J(u8"Hires"));
        hiresEnabled_->SetValue(false);hr->Add(hiresEnabled_,0,wxALIGN_CENTER_VERTICAL);hr->AddStretchSpacer();
        hiresSize_=new wxStaticText(settingsPage_,wxID_ANY,"",wxDefaultPosition,wxDefaultSize,wxST_ELLIPSIZE_END);
        hiresSize_->SetMinSize(FromDIP(wxSize(150,-1)));hr->Add(hiresSize_,0,wxALIGN_CENTER_VERTICAL);
        st->Add(hr,0,wxEXPAND|wxALL,8);
        settingsPage_->SetSizer(st);right->Add(settingsPage_,0,wxEXPAND|wxBOTTOM,8);
        hiresEnabled_->Bind(wxEVT_CHECKBOX,[this](wxCommandEvent&){refreshHires();});
        for(auto* dim:{width_,height_}){
            dim->Bind(wxEVT_SPINCTRL,[this](wxSpinEvent&){refreshHires();});
            dim->Bind(wxEVT_TEXT,[this](wxCommandEvent&){refreshHires();});
        }
        refreshHires();
        auto* resultHead=new wxBoxSizer(wxHORIZONTAL);resultHead->Add(heading(rightPanel,J(u8"生成結果"),2),0,wxALIGN_CENTER_VERTICAL);resultHead->AddStretchSpacer();
        open_=new wxButton(rightPanel,wxID_ANY,J(u8"保存先を開く"));open_->Disable();open_->Bind(wxEVT_BUTTON,[this](wxCommandEvent&){if(!resultDir_.empty())wxLaunchDefaultApplication(W(resultDir_));});
        resultHead->Add(open_,0);right->Add(resultHead,0,wxEXPAND|wxBOTTOM,6);
        auto* saveRow=new wxBoxSizer(wxHORIZONTAL);
        saveRow->Add(new wxStaticText(rightPanel,wxID_ANY,J(u8"保存先")),0,wxALIGN_CENTER_VERTICAL|wxRIGHT,6);
        saveFolder_=new wxDirPickerCtrl(rightPanel,wxID_ANY,W(P(wxGetCwd())/L"outpts"),J(u8"保存先を選択"),wxDefaultPosition,wxDefaultSize,wxDIRP_USE_TEXTCTRL);
        saveFolder_->GetPickerCtrl()->SetLabel(J(u8"変更..."));
        saveRow->Add(saveFolder_,1,wxEXPAND);right->Add(saveRow,0,wxEXPAND|wxBOTTOM,6);
        preview_=new Preview(rightPanel,FromDIP(wxSize(180,180)));right->Add(preview_,1,wxEXPAND);
        result_=new wxStaticText(rightPanel,wxID_ANY,"",wxDefaultPosition,wxDefaultSize,wxST_ELLIPSIZE_END);right->Add(result_,0,wxEXPAND|wxTOP|wxBOTTOM,5);
        logToggle_=new wxCheckBox(rightPanel,wxID_ANY,J(u8"実行ログを表示"));right->Add(logToggle_,0,wxBOTTOM,5);
        logs_=new wxTextCtrl(rightPanel,wxID_ANY,"",wxDefaultPosition,FromDIP(wxSize(-1,100)),wxTE_MULTILINE|wxTE_READONLY|wxTE_DONTWRAP);
        right->Add(logs_,0,wxEXPAND|wxBOTTOM,5);logs_->Hide();logToggle_->Bind(wxEVT_CHECKBOX,[this,rightPanel](wxCommandEvent&){logs_->Show(logToggle_->GetValue());rightPanel->Layout();});
        rightPanel->SetSizer(right);workspace->Add(rightPanel,1,wxEXPAND|wxLEFT|wxRIGHT,8);outer->Add(workspace,1,wxEXPAND|wxTOP,8);
        outer->Add(new wxStaticLine(panel),0,wxEXPAND);
        auto* footer=new wxBoxSizer(wxHORIZONTAL);auto* progress=new wxBoxSizer(wxVERTICAL);
        status_=new wxStaticText(panel,wxID_ANY,J(u8"待機中"));progress->Add(status_,0,wxBOTTOM,4);gauge_=new wxGauge(panel,wxID_ANY,100);progress->Add(gauge_,0,wxEXPAND);
        footer->Add(progress,1,wxALIGN_CENTER_VERTICAL|wxRIGHT,16);
        cancel_=new wxButton(panel,wxID_ANY,J(u8"中断"),wxDefaultPosition,FromDIP(wxSize(90,36)));cancel_->Disable();
        generate_=new wxButton(panel,wxID_ANY,J(u8"画像を生成"),wxDefaultPosition,FromDIP(wxSize(150,36)));generate_->SetDefault();
        generate_->Bind(wxEVT_BUTTON,[this](wxCommandEvent&){start();});cancel_->Bind(wxEVT_BUTTON,[this](wxCommandEvent&){stop();});
        footer->Add(cancel_,0,wxALIGN_CENTER_VERTICAL|wxRIGHT,8);footer->Add(generate_,0,wxALIGN_CENTER_VERTICAL);
        outer->Add(footer,0,wxEXPAND|wxALL,10);panel->SetSizer(outer);
        updateControls();if(root_.empty()){status_->SetLabel(J(u8"モデルまたはCLIが見つかりません"));generate_->Disable();}Centre();
    }
    void preset(){bool base=model_->GetSelection()==1;steps_->SetValue(base?30:4);cfg_->SetValue(base?4.0:1.0);scheduler_->SetSelection(base?1:0);
    }
    // Only remove files created by this run; never recursively remove user data.
    void cleanRun(){
        if(runDir_.empty())return;
        if(!debugOutput_){
            std::error_code ec;
            for(const auto* name:{L"image.png",L"generation.log",L"prompt.txt",L"negative.txt",L"command.txt"})
                fs::remove(runDir_/name,ec);
            fs::remove(runDir_,ec);
        }
        runDir_.clear();log_.clear();
    }
    bool makeRunDir(std::error_code& ec){
        fs::path base=debugOutput_?root_/L"debug-output":fs::temp_directory_path(ec);
        if(ec)return false;
        if(debugOutput_){fs::create_directories(base,ec);if(ec)return false;}
        auto stamp=wxDateTime::Now().Format("%Y%m%d-%H%M%S");
        for(unsigned i=0;i<1000;++i){
            auto candidate=base/P("anima-gui-"+stamp+wxString::Format("-%lu-%03u",GetCurrentProcessId(),i));
            if(fs::create_directory(candidate,ec)){runDir_=candidate;return true;}
            if(ec&&ec!=std::errc::file_exists)return false;
            ec.clear();
        }
        ec=std::make_error_code(std::errc::file_exists);return false;
    }
    // Allocate the first unused 3-digit suffix, without overwriting a file
    // even if another GUI process saves during the same second.
    static bool publishImage(const fs::path& src,const fs::path& dir,const wxString& stamp,fs::path& dest,DWORD& error){
        for(unsigned seq=1;seq<=999;++seq){
            auto path=dir/P(stamp+wxString::Format("-%03u.png",seq));
            if(CopyFileW(src.c_str(),path.c_str(),TRUE)){dest=path;return true;}
            error=GetLastError();
            if(error!=ERROR_FILE_EXISTS&&error!=ERROR_ALREADY_EXISTS)return false;
        }
        error=ERROR_FILE_EXISTS;return false;
    }
    void fail(const wxString& s){
        cleanRun();
        status_->SetLabel(s);logs_->AppendText("\n"+s+"\n");
        if(smoke_){*smokeExit_=1;writeSmoke(false,s);Destroy();}
        else {logToggle_->SetValue(true);logs_->Show();logs_->GetParent()->Layout();wxMessageBox(s,J(u8"生成できません"),wxOK|wxICON_ERROR,this);}
    }
    void busy(bool yes){
        generate_->Enable(!yes);cancel_->Enable(yes);
        inputPanel_->Enable(!yes);settingsPage_->Enable(!yes);saveFolder_->Enable(!yes);if(!yes){updateControls();refreshHires();}
    }
    void start(){
        if(process_)return;
        if(root_.empty()||!isFile(cli_)){fail(wxString::FromUTF8(u8"CLIとモデルを配置してください"));return;}
        const int selected=model_->GetSelection();
        if(selected<0||selected>1){fail("Invalid model");return;}
        if(prompt_->GetValue().Trim().Trim(false).empty()){revealInput(0);fail(wxString::FromUTF8(u8"プロンプトを入力してください"));return;}
        if(width_->GetValue()%16||height_->GetValue()%16){fail(wxString::FromUTF8(u8"幅と高さは16の倍数にしてください"));return;}
        long long seed=42;
        if(!seed_->GetValue().ToLongLong(&seed)){fail(wxString::FromUTF8(u8"SEEDは整数で指定してください"));return;}
        const auto models=root_/L"models-win";
        auto diffusion=models/files[selected];
        for(const auto& f:std::vector<fs::path>{diffusion,models/L"qwen3-q4.gguf",models/L"vae.safetensors",models/L"taew.safetensors"}){
            if(!isFile(f)){fail(wxString::FromUTF8(u8"モデルファイルがありません: ")+W(f));return;}
        }
        bool snap=snapAvailable_&&snapEnabled_->GetValue(),ll=llAvailable_&&llEnabled_->GetValue();
        bool hires=hiresEnabled_->GetValue();
        if(hires){
            if(ll){fail(J(u8"現在はLLLiteとHiresを同時に使用できません"));return;}
            if(width_->GetValue()>8192||height_->GetValue()>8192){
                fail(J(u8"Hiresの幅と高さは8192以下にしてください"));return;
            }
        }
        if(snap){
            if(!isFile(models/L"snapref_v3.safetensors")){revealInput(1);fail(J(u8"SnapRef v3のモデルがありません"));return;}
            if(!refEntries_.size()){revealInput(1);fail(J(u8"SnapRefの参照画像を追加してください"));return;}
            if(duoMode()&&refEntries_.size()>2){revealInput(1);fail(J(u8"duoは1キャラクター1枚、最大2枚です"));return;}
            if(mixMode()){
                for(size_t c=0;c<cards_.size();++c)saveCard(c);
                size_t active=0,characters=0;for(const auto& r:refEntries_)if(r.weight>0){++active;if(r.role!=2)++characters;}
                if(active>8||(mixTwo_->GetValue()&&characters>2)){revealInput(1);fail(J(u8"Mixは最大8枚、2キャラ指定時のキャラ画像は最大2枚です"));return;}
            }
            for(unsigned i=0;i<refEntries_.size();++i){wxImage check;
                if(mixMode()&&refEntries_[i].weight==0)continue;
                if(!isFile(P(referencePath(i)))||!check.LoadFile(referencePath(i))){revealInput(1);fail(J(u8"参照画像を読み込めません: ")+referencePath(i));return;}}

        }
        if(ll){
            int i=llModel_->GetSelection();wxImage source;
            if(i<0||size_t(i)>=llFiles_.size()||!isFile(llFiles_[i])){revealInput(2);fail(J(u8"LLLiteモデルを選択してください"));return;}
            if(control_->GetPath().empty()||!source.LoadFile(control_->GetPath())){revealInput(2);fail(J(u8"制御画像を選択してください"));return;}
            if(inpaint()){
                wxImage m;if(mask_->GetPath().empty()||!m.LoadFile(mask_->GetPath())){revealInput(2);fail(J(u8"インペイント用マスクを選択してください"));return;}
                if(m.GetSize()!=source.GetSize()){revealInput(2);fail(J(u8"元画像とマスクのサイズを揃えてください"));return;}
            }
        }
        std::error_code ec;
        auto cache=models/L"refs"/L"cache";
        if(snap&&snapCache_->GetValue())fs::create_directories(cache,ec);
        if(ec||!prepareEnvironment(cache,snap&&snapCache_->GetValue())){fail(J(u8"参照キャッシュの準備に失敗しました"));return;}
        cleanRun();
        const auto chosen=saveFolder_->GetPath();
        if(chosen.empty()){fail(J(u8"保存先を指定してください"));return;}
        saveDir_=fs::absolute(P(chosen),ec);
        if(ec){fail(wxString::FromUTF8(ec.message()));return;}
        fs::create_directories(saveDir_,ec);
        if(ec){fail(J(u8"保存先を作成できません: ")+W(saveDir_));return;}
        if(!makeRunDir(ec)){fail(J(u8"一時フォルダを作成できません: ")+wxString::FromUTF8(ec.message()));return;}
        output_=runDir_/L"image.png";log_=runDir_/L"generation.log";
        auto pfile=runDir_/L"prompt.txt",nfile=runDir_/L"negative.txt";
        const auto effectivePrompt=loraAvailable_?prompt_->GetValue():withoutLoraTags(prompt_->GetValue());
        if(!writeUtf8(pfile,effectivePrompt)||!writeUtf8(nfile,negative_->GetValue())){fail("Cannot save prompt files");return;}
        std::vector<std::wstring> args={cli_.wstring(),L"--diffusion-model",diffusion.wstring(),L"--llm",(models/L"qwen3-q4.gguf").wstring(),
            L"--vae",(models/L"vae.safetensors").wstring(),L"--taesd",(models/L"taew.safetensors").wstring(),L"--lora-model-dir",loraAvailable_?(models/L"loras").wstring():std::wstring(),
            L"--mmap",L"--attn-type",L"flash",L"--prompt-file",pfile.wstring(),L"--negative-prompt-file",nfile.wstring(),
            L"-W",std::to_wstring(width_->GetValue()),L"-H",std::to_wstring(height_->GetValue()),L"--steps",std::to_wstring(steps_->GetValue()),
            L"--cfg-scale",num(cfg_->GetValue()),L"--sampling-method",L"euler",L"--scheduler",scheduler_->GetStringSelection().ToStdWstring(),L"-s",std::to_wstring(seed),
            L"-t",std::to_wstring(threads_->GetValue()),L"-o",output_.wstring()};
        if(hires)args.insert(args.end(),{L"--hires",L"--hires-width",std::to_wstring(width_->GetValue()*2),
            L"--hires-height",std::to_wstring(height_->GetValue()*2),L"--hires-sigmas",L"0.8,0.0"});
        bool anyMix=false;if(mixMode())for(const auto& r:refEntries_)anyMix|=r.weight>0;
        if(snap&&(!mixMode()||anyMix)){
            args.insert(args.end(),{L"--snapref",(models/L"snapref_v3.safetensors").wstring(),L"--snapref-mode",snapModes[std::max(0,snapMode_->GetSelection())],L"--snapref-strength",num(snapStrength_->GetValue()),L"--snapref-mp",num(snapMP_->GetValue())});
            std::wstring modes,weights;
            for(unsigned i=0;i<refEntries_.size();++i){
                const auto& ref=refEntries_[i];
                if(mixMode()&&ref.weight==0.0)continue;
                args.push_back(L"-r");args.push_back(ref.path.ToStdWstring());
                if(mixMode()){
                    if(!modes.empty()){modes+=L",";weights+=L",";}
                    modes+=mixTwo_->GetValue()&&ref.role!=2?(ref.role==0?L"char_duo":L"duo"):mixRoleCodes[ref.role];
                    weights+=num(ref.weight);
                }
            }
            if(mixMode())args.insert(args.end(),{L"--snapref-mix-modes",modes,L"--snapref-mix-weights",weights,L"--snapref-mix-fidelity",num(mixFidelity_->GetValue())});
        }
        if(ll){
            args.insert(args.end(),{L"--lllite",llFiles_[llModel_->GetSelection()].wstring(),L"--control-image",control_->GetPath().ToStdWstring(),L"--lllite-strength",num(llStrength_->GetValue())});
            if(inpaint())args.insert(args.end(),{L"-i",control_->GetPath().ToStdWstring(),L"--mask",mask_->GetPath().ToStdWstring(),L"--strength",num(denoise_->GetValue())});
        }
        std::wstring cmd;for(const auto& a:args){if(!cmd.empty())cmd+=L' ';cmd+=quote(a);}
        if(debugOutput_&&!writeUtf8(runDir_/L"command.txt",wxString(cmd))){fail("Cannot save generation settings");return;}
        SECURITY_ATTRIBUTES sa{sizeof(sa),nullptr,TRUE};
        HANDLE lh=CreateFileW(log_.c_str(),GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,&sa,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
        HANDLE in=CreateFileW(L"NUL",GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,&sa,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
        if(lh==INVALID_HANDLE_VALUE||in==INVALID_HANDLE_VALUE){if(lh!=INVALID_HANDLE_VALUE)CloseHandle(lh);if(in!=INVALID_HANDLE_VALUE)CloseHandle(in);fail("Cannot open process log");return;}
        STARTUPINFOW si{};si.cb=sizeof(si);si.dwFlags=STARTF_USESTDHANDLES;si.hStdInput=in;si.hStdOutput=lh;si.hStdError=lh;
        PROCESS_INFORMATION pi{};
        BOOL ok=CreateProcessW(cli_.c_str(),cmd.data(),nullptr,nullptr,TRUE,CREATE_NO_WINDOW|CREATE_UNICODE_ENVIRONMENT,childEnvironment_.data(),root_.c_str(),&si,&pi);
        DWORD err=GetLastError();CloseHandle(lh);CloseHandle(in);
        if(!ok){fail(wxString::Format("CreateProcess failed: %lu",err));return;}
        CloseHandle(pi.hThread);process_=pi.hProcess;cancelled_=false;offset_=0;sampled_=0;samplingTotal_=0;sampling_=false;decoding_=false;samplingPass_=0;runningHires_=hires;progressTail_.clear();start_=std::chrono::steady_clock::now();
        logs_->Clear();status_->SetLabel(wxString::FromUTF8(u8"生成中..."));gauge_->SetValue(0);busy(true);timer_.Start(250);
    }
    void appendLog(){
        std::error_code ec;auto size=fs::file_size(log_,ec);if(ec||size<=offset_)return;
        auto count=std::min<std::uintmax_t>(size-offset_,65536);
        std::string bytes(static_cast<size_t>(count),'\0');
        std::ifstream in(log_,std::ios::binary);if(!in)return;
        in.seekg(static_cast<std::streamoff>(offset_));in.read(bytes.data(),static_cast<std::streamsize>(count));
        auto n=in.gcount();if(n<=0)return;offset_+=static_cast<std::uintmax_t>(n);bytes.resize(static_cast<size_t>(n));
        // Progress lines are rewritten with CR/ANSI terminal erase in sd-cli.
        std::string clean;clean.reserve(bytes.size());
        for(size_t i=0;i<bytes.size();++i){
            char c=bytes[i];
            if(c=='\x1b'&&i+1<bytes.size()&&bytes[i+1]=='['){i+=2;while(i<bytes.size()&&!(bytes[i]>='@'&&bytes[i]<='~'))++i;continue;}
            if(c=='\r'){if(i+1>=bytes.size()||bytes[i+1]!='\n')clean+='\n';}else clean+=c;
        }
        progressTail_+=clean;
        size_t pos=0;
        while(true){
            auto end=progressTail_.find('\n',pos);if(end==std::string::npos)break;
            auto line=progressTail_.substr(pos,end-pos);pos=end+1;
            if(line.find("sampling started:")!=std::string::npos){
                sampling_=true;decoding_=false;sampled_=0;++samplingPass_;
                auto a=line.find("steps=");int n=0;
                if(a!=std::string::npos&&sscanf_s(line.c_str()+a+6,"%d",&n)==1&&n>0)samplingTotal_=n;
            }
            if(sampling_&&line.find("s/it")!=std::string::npos){
                auto a=line.rfind('|');int n=0,total=0;
                if(a!=std::string::npos&&sscanf_s(line.c_str()+a+1,"%d/%d",&n,&total)==2&&total>0&&n>=0&&n<=total){
                    sampled_=n;samplingTotal_=total;
                }
            }
            if(line.find("sample completed in")!=std::string::npos){sampling_=false;decoding_=true;}
        }
        progressTail_.erase(0,pos);if(progressTail_.size()>4096)progressTail_.clear();
        auto text=wxString::FromUTF8(clean.data(),clean.size());
        if(text.empty()&&!clean.empty())text=wxString::From8BitData(clean.data(),clean.size());
        logs_->AppendText(text);
        if(logs_->GetLastPosition()>100000)logs_->Remove(0,logs_->GetLastPosition()-80000);
    }
    void tick(wxTimerEvent&){
        if(!process_)return;
        appendLog();DWORD code=STILL_ACTIVE;
        if(!GetExitCodeProcess(process_,&code))code=1;
        if(code==STILL_ACTIVE){
            auto s=std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now()-start_).count();
            wxString stage=J(u8"モデル・条件の準備中");
            if(decoding_){
                if(runningHires_&&samplingPass_==1){stage=J(u8"2パス目の準備中");gauge_->SetValue(48);}
                else {stage=J(u8"画像の復号・保存中");gauge_->SetValue(95);}
            }
            else if(sampling_&&samplingTotal_>0){
                stage=(runningHires_?wxString::Format(J(u8"%dパス目  "),std::min(2,samplingPass_)):wxString())+J(u8"生成ステップ ")+wxString::Format("%d / %d",sampled_,samplingTotal_);
                int span=runningHires_?47:94,base=runningHires_&&samplingPass_>=2?47:0;
                gauge_->SetValue(std::min(94,base+sampled_*span/samplingTotal_));
            }else gauge_->Pulse();
            status_->SetLabel(stage+wxString::Format(J(u8"   %lld 秒"),static_cast<long long>(s)));
            return;
        }
        timer_.Stop();appendLog();CloseHandle(process_);process_=nullptr;busy(false);
        if(cancelled_){cleanRun();status_->SetLabel(wxString::FromUTF8(u8"中断しました"));gauge_->SetValue(0);return;}
        if(code!=0||!preview_->load(output_)){
            gauge_->SetValue(0);fail(wxString::Format(wxString::FromUTF8(u8"生成失敗 (exit=%lu)。ログを確認してください。"),code));return;
        }
        auto size=preview_->dimensions();
        if(runningHires_&&(size.x!=width_->GetValue()*2||size.y!=height_->GetValue()*2)){fail(J(u8"2パス目の出力サイズが設定と一致しません"));return;}
        fs::path published;DWORD error=0;
        if(!publishImage(output_,saveDir_,wxDateTime::Now().Format("%Y%m%d-%H%M%S"),published,error)){
            fail(J(u8"画像を保存できません: ")+W(saveDir_)+wxString::Format(" (error=%lu)",error));return;
        }
        cleanRun();output_=published;
        gauge_->SetValue(100);
        const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start_).count();
        status_->SetLabel(wxString::Format(J(u8"生成完了   %.1f 秒"),elapsed));
        result_->SetLabel(wxString::Format("%d x %d",size.x,size.y));result_->SetToolTip(W(output_));resultDir_=saveDir_;open_->Enable();
        if(smoke_){*smokeExit_=0;writeSmoke(true,wxString("GUI preview decoded\n")+status_->GetLabel());Destroy();}
    }
    void stop(){
        if(!process_)return;cancelled_=true;cancel_->Disable();
        if(!TerminateProcess(process_,1)){cancelled_=false;cancel_->Enable();status_->SetLabel("Could not terminate child process");}
    }
    void onClose(wxCloseEvent& e){
        if(process_&&e.CanVeto()&&wxMessageBox(wxString::FromUTF8(u8"生成を中断して終了しますか？"),"Anima CPU",wxYES_NO|wxICON_QUESTION,this)!=wxYES){e.Veto();return;}
        if(process_){TerminateProcess(process_,1);WaitForSingleObject(process_,2000);CloseHandle(process_);process_=nullptr;}
        timer_.Stop();cleanRun();e.Skip();
    }

    void layoutCheck(){
        // Isolated UI test with no inference. Render the frame off-screen, without focus.
        SetSize(FromDIP(wxSize(1360,840)));
        Move(-20000,-20000);
        ShowWithoutActivating();
        Layout();
        auto capture=[this](const wchar_t* file)->bool{
            HWND window=(HWND)GetHandle();
            RECT r{};if(!GetWindowRect(window,&r))return false;
            int w=r.right-r.left,h=r.bottom-r.top;if(w<1||h<1)return false;
            HDC screen=GetDC(window),dc=CreateCompatibleDC(screen);
            BITMAPINFO bmi{};bmi.bmiHeader.biSize=sizeof(BITMAPINFOHEADER);
            bmi.bmiHeader.biWidth=w;bmi.bmiHeader.biHeight=-h;bmi.bmiHeader.biPlanes=1;bmi.bmiHeader.biBitCount=32;bmi.bmiHeader.biCompression=BI_RGB;
            void* pixels=nullptr;HBITMAP bm=CreateDIBSection(dc,&bmi,DIB_RGB_COLORS,&pixels,nullptr,0);
            bool ok=false;
            if(bm&&pixels){
                auto old=SelectObject(dc,bm);
                if(PrintWindow(window,dc,2)){
                    wxImage im(w,h);auto* dst=im.GetData();const auto* src=static_cast<const unsigned char*>(pixels);
                    for(int i=0;i<w*h;++i){dst[i*3]=src[i*4+2];dst[i*3+1]=src[i*4+1];dst[i*3+2]=src[i*4];}
                    ok=im.SaveFile(W(root_/L"gui"/file),wxBITMAP_TYPE_PNG);
                }
                SelectObject(dc,old);DeleteObject(bm);
            }
            DeleteDC(dc);ReleaseDC(window,screen);return ok;
        };

        Layout();Update();
        bool ok=prompt_->GetValue().empty()&&negative_->GetValue().empty()&&
            P(saveFolder_->GetPath())==P(wxGetCwd())/L"outpts"&&capture(L"layout-basic.png");
        auto positive=prompt_->GetValue();negative_->SetValue("blurry, low quality");
        promptTabs_->SetSelection(1);Layout();Update();ok=capture(L"layout-negative.png")&&ok;
        ok=ok&&negative_->IsShownOnScreen()&&!prompt_->IsShownOnScreen();
        promptTabs_->SetSelection(0);Layout();Update();
        ok=ok&&prompt_->GetValue()==positive&&negative_->GetValue()=="blurry, low quality"&&prompt_->IsShownOnScreen();
        negative_->Clear();
        ok=ok&&!hiresEnabled_->GetValue()&&hiresSize_->GetLabel().empty();
        hiresEnabled_->SetValue(true);refreshHires();Layout();Update();
        ok=ok&&hiresSize_->GetLabel()==J(u8"出力: 1024 x 1024");
        ok=capture(L"layout-hires.png")&&ok;
        hiresEnabled_->SetValue(false);refreshHires();
        ok=ok&&hiresSize_->GetLabel().empty()&&width_->GetValue()==512&&height_->GetValue()==512;
        auto data=root_/L"test-win"/L"lllite";
        snapEnabled_->SetValue(true);appendRef(W(data/L"base_turbo_lllite.png"));appendRef(W(root_/L"outputs-win"/L"gui-20261229-134642-23556"/L"image.png"));snapMode_->SetSelection(5);
        refEntries_[0].role=0;refEntries_[1].role=2;refEntries_[1].weight=.85;
        llEnabled_->SetValue(true);chooseLL(L"anima-lllite-any-test-like-v2.safetensors");
        control_->SetPath(W(data/L"control-cat.png"));refreshImage(control_,controlPreview_);
        preview_->load(data/L"base_turbo_inpaint.png");
        updateControls();Layout();Update();ok=capture(L"layout-inputs.png")&&ok;
        chooseLL(L"anima-lllite-inpainting-v2.safetensors");
        control_->SetPath(W(data/L"base_turbo_lllite.png"));mask_->SetPath(W(data/L"mask.png"));
        refreshImage(control_,controlPreview_);refreshImage(mask_,maskPreview_);updateControls();Layout();Update();
        ok=capture(L"layout-lllite.png")&&ok;
        appendRef(W(data/L"base_turbo_inpaint.png"));refPage_=1;updateControls();Layout();Update();
        ok=capture(L"layout-snapref.png")&&ok;
        // A different page must expose the third image and leave the fourth empty.
        ok=ok&&cards_[0].loaded==refEntries_[2].path&&cards_[1].loaded.empty();
        refPage_=0;updateControls();
        cards_[1].role->SetSelection(1);cards_[1].weight->SetValue(.65);saveCard(1);
        snapEnabled_->SetValue(false);updateControls();snapEnabled_->SetValue(true);updateControls();
        ok=ok&&refEntries_[1].role==1&&std::abs(refEntries_[1].weight-.65)<.001&&cards_[1].loaded==refEntries_[1].path;
        std::ofstream f(root_/L"gui"/L"layout-result.txt");
        auto record=[&](const char* name,wxWindow* w){auto c=w->GetClientSize(),m=w->GetSizer()?w->GetSizer()->GetMinSize():w->GetMinSize();
            f<<name<<" client="<<c.x<<"x"<<c.y<<" min="<<m.x<<"x"<<m.y<<"\n";return c.x>=m.x&&c.y>=m.y;};
        ok=record("snap",snapSection_)&&ok;ok=record("lllite",llSection_)&&ok;ok=record("settings",settingsPage_)&&ok;
        hiresEnabled_->SetValue(true);refreshHires();SetSize(GetMinSize());Layout();updateControls();Update();
        ok=record("minimum-snap",snapSection_)&&ok;ok=record("minimum-lllite",llSection_)&&ok;ok=record("minimum-settings",settingsPage_)&&ok;
        ok=capture(L"layout-minimum.png")&&ok;
        f<<"capture="<<ok<<"\n";
        *smokeExit_=ok?0:1;Destroy();
    }
    void writeSmoke(bool ok,const wxString& message){
        if(root_.empty())return;
        std::ofstream f(root_/L"gui"/P(smokeMode_=="basic"?"smoke-result.txt":"smoke-"+smokeMode_+"-result.txt"),std::ios::binary|std::ios::trunc);
        f<<(ok?"GUI_SMOKE_OK":"GUI_SMOKE_FAILED")<<"\n"<<message.utf8_str().data()<<"\n";
        if(ok){auto s=preview_->dimensions();f<<"image="<<output_.u8string()<<"\nwidth="<<s.x<<"\nheight="<<s.y<<"\n";}
    }
};
class AnimaApp:public wxApp {
    int code_=0;
public:
    bool OnInit() override{
        wxInitAllImageHandlers();
        wxString mode;bool debugOutput=false;for(int i=1;i<argc;++i){
            wxString a=argv[i];if(a=="--smoke-test")mode="basic";
            else if(a=="--smoke-combined")mode="combined";
            else if(a=="--smoke-inpaint")mode="inpaint";
            else if(a=="--smoke-snapref")mode="snapref";
            else if(a=="--smoke-lllite")mode="lllite";
            else if(a=="--smoke-snapref-multi")mode="snapref-multi";
            else if(a=="--smoke-snapref-style")mode="snapref-style";
            else if(a=="--smoke-snapref-duo")mode="snapref-duo";
            else if(a=="--smoke-snapref-char-duo")mode="snapref-char-duo";
            else if(a=="--smoke-snapref-duo-cfg")mode="snapref-duo-cfg";
            else if(a=="--smoke-snapref-mix")mode="snapref-mix";
            else if(a=="--smoke-snapref-mix-cfg")mode="snapref-mix-cfg";
            else if(a=="--smoke-snapref-mix-duo")mode="snapref-mix-duo";
            else if(a=="--smoke-snapref-mix-zero")mode="snapref-mix-zero";
            else if(a=="--smoke-input-combined")mode="input-combined";
            else if(a=="--smoke-hires")mode="hires";
            else if(a=="--smoke-hires-snapref")mode="hires-snapref";
            else if(a=="--check-optional-models")mode="optional-models";
            else if(a=="--layout-check")mode="layout";
            else if(a=="--debug-output")debugOutput=true;
        }
        auto* frame=new MainFrame(mode,&code_,debugOutput);
        SetTopWindow(frame);if(mode.empty())frame->Show();return true;
    }
    int OnExit() override{return code_;}
};
wxIMPLEMENT_APP(AnimaApp);