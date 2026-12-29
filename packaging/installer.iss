; Windows installer (per user, no administrator rights needed).
; Build the app first (BUILD.md), then:  ISCC /DAppVersion=1.1.4 packaging\installer.iss
; Installing over another version closes it, uninstalls it in view, then installs the new one.
; Photos, videos and projects are never touched.
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#define AppTitle "PortraitAI Studio"
#define Exe "PortraitAIStudio.exe"
#define Id "B7D2F0C4-51E9-4C0B-9A36-2E8F4D7A1C93"
[Setup]
AppId={{{#Id}}
AppName={#AppTitle}
AppVersion={#AppVersion}
AppVerName={#AppTitle} {#AppVersion}
AppPublisher=yunyu97
AppPublisherURL=https://github.com/yunyu97/portraitai-studio
VersionInfoVersion={#AppVersion}
DefaultDirName={autopf}\{#AppTitle}
DisableProgramGroupPage=yes
DisableReadyPage=no
PrivilegesRequired=lowest
OutputDir=..\installer
OutputBaseFilename=PortraitAIStudio-windows-setup
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\{#Exe}
#ifdef Fast
; quick, larger package for the upgrade test only
Compression=zip/1
SolidCompression=no
#else
Compression=lzma2/max
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4
#endif
WizardStyle=modern
CloseApplications=no
MinVersion=10.0
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Tasks]
Name: desktopicon; Description: "Create a desktop shortcut"

[Files]
Source: "..\dist\PortraitAIStudio\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{autoprograms}\{#AppTitle}"; Filename: "{app}\{#Exe}"
Name: "{autodesktop}\{#AppTitle}"; Filename: "{app}\{#Exe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#Exe}"; Description: "Open {#AppTitle}"; Flags: nowait postinstall skipifsilent

[Code]
const
  AppKey = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{{#Id}}_is1';
var
  Page: TOutputProgressWizardPage;
  OldVersion, OldFolder, OldUninstaller, Removed: String;
  Copies: TStringList;

procedure FindOld;
begin
  OldVersion := ''; OldFolder := ''; OldUninstaller := '';
  if RegQueryStringValue(HKCU, AppKey, 'UninstallString', OldUninstaller) then begin
    OldUninstaller := RemoveQuotes(OldUninstaller);
    if not RegQueryStringValue(HKCU, AppKey, 'DisplayVersion', OldVersion) then OldVersion := '(unknown)';
    RegQueryStringValue(HKCU, AppKey, 'InstallLocation', OldFolder);
  end;
end;

{ Versions up to 1.1.3 came as a zip, so Windows has no record of them. Look for unzipped copies
  in the usual places; the model file makes sure it really is this app. }
procedure LookIn(Folder: String; Depth: Integer);
var
  F: TFindRec;
begin
  if FileExists(Folder + '\{#Exe}') and FileExists(Folder + '\_internal\models\retouch_unet.onnx') then begin
    if CompareText(Folder, RemoveBackslash(OldFolder)) <> 0 then Copies.Add(Folder);
    exit;
  end;
  if (Depth > 0) and FindFirst(Folder + '\*', F) then
    try
      repeat
        { $400: junctions and links are not followed }
        if (F.Attributes and FILE_ATTRIBUTE_DIRECTORY <> 0) and (F.Attributes and $400 = 0) and
           (F.Name <> '.') and (F.Name <> '..') then
          LookIn(Folder + '\' + F.Name, Depth - 1);
      until not FindNext(F);
    finally
      FindClose(F);
    end;
end;

procedure InitializeWizard;
begin
  Copies := TStringList.Create;
  FindOld;
  Page := CreateOutputProgressPage('Removing the older version',
    'The {#AppTitle} already on this computer is uninstalled before the new one is installed. ' +
    'Your photos, videos and projects are kept.');
end;

function UpdateReadyMemo(Space, NewLine, UserInfo, Dir, SetupType, Components, Group, Tasks: String): String;
begin
  Result := '';
  if OldUninstaller <> '' then
    Result := 'Installed version to uninstall first:' + NewLine + Space + '{#AppTitle} ' + OldVersion + NewLine +
      Space + 'Your photos, videos and projects are kept.' + NewLine + NewLine;
  Result := Result + 'Version to install:' + NewLine + Space + '{#AppTitle} {#AppVersion}' + NewLine + NewLine + Dir;
  if Tasks <> '' then Result := Result + NewLine + NewLine + Tasks;
end;

procedure Step(Text, Detail: String; Position: Integer);
begin
  Log(Text + ' ' + Detail);
  Page.SetText(Text, Detail);
  Page.SetProgress(Position, 4);
  if not WizardSilent then Sleep(700);
end;

function IsRunning: Boolean;
var
  Code: Integer;
begin
  Result := Exec(ExpandConstant('{cmd}'), '/C tasklist /NH /FI "IMAGENAME eq {#Exe}" | find /I "{#Exe}"', '',
    SW_HIDE, ewWaitUntilTerminated, Code) and (Code = 0);
end;

procedure CloseApp;
var
  Code: Integer;
begin
  { /T also ends a running ffmpeg export, which would keep files locked }
  Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /T /IM "{#Exe}"', '', SW_HIDE, ewWaitUntilTerminated, Code);
  Sleep(1000);
end;

function UninstallOld: String;
var
  Code, I: Integer;
  Mode: String;
begin
  Result := '';
  Step('Uninstalling version ' + OldVersion + '…', OldFolder, 2);
  if FileExists(OldUninstaller) then begin
    { /SILENT shows the uninstaller's own progress window }
    if WizardSilent then Mode := '/VERYSILENT' else Mode := '/SILENT';
    if not Exec(OldUninstaller, Mode + ' /SUPPRESSMSGBOXES /NORESTART', '', SW_SHOW, ewWaitUntilTerminated, Code) then
      Log('The uninstaller did not start: ' + SysErrorMessage(Code));
    for I := 1 to 240 do begin
      if not RegKeyExists(HKCU, AppKey) and not FileExists(AddBackslash(OldFolder) + '{#Exe}') and
         not FileExists(OldUninstaller) then break;
      Sleep(500);
    end;
    if RegKeyExists(HKCU, AppKey) or FileExists(AddBackslash(OldFolder) + '{#Exe}') then begin
      Result := 'Version ' + OldVersion + ' could not be uninstalled. Remove it under Settings > Apps > Installed apps, then run this again.';
      exit;
    end;
  end;
  Removed := 'Version ' + OldVersion + ' was uninstalled first. ';
end;

procedure OfferToDelete(Folder: String);
begin
  Log('Unzipped copy found: ' + Folder);
  if SuppressibleMsgBox('There is also an older unzipped copy of {#AppTitle} here:' + #13#10#13#10 + Folder + #13#10#13#10 +
     'Delete that copy? Only the app''s own files are deleted; anything else in the folder is kept.',
     mbConfirmation, MB_YESNO, IDNO) <> IDYES then exit;
  Step('Deleting the older unzipped copy…', Folder, 3);
  DelTree(Folder + '\_internal', True, True, True);
  if DeleteFile(Folder + '\{#Exe}') and not DirExists(Folder + '\_internal') then
    Removed := Removed + 'An older unzipped copy was deleted. '
  else
    Removed := Removed + 'An older unzipped copy could not be deleted completely: ' + Folder + '. ';
  RemoveDir(Folder);  { only succeeds when empty }
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  I: Integer;
begin
  Result := '';
  Removed := '';
  FindOld;
  Copies.Clear;
  LookIn(ExpandConstant('{%USERPROFILE}\Downloads'), 2);
  LookIn(ExpandConstant('{userdesktop}'), 2);
  LookIn(ExpandConstant('{userdocs}'), 2);
  if IsRunning then begin
    if SuppressibleMsgBox('{#AppTitle} is open. Save your work in it first, then click OK to close it and continue.',
       mbInformation, MB_OKCANCEL, IDOK) <> IDOK then begin
      Result := '{#AppTitle} is still open. Nothing was changed.';
      exit;
    end;
  end;
  Page.Show;
  try
    if IsRunning then begin
      Step('Closing {#AppTitle}…', '', 1);
      CloseApp;
    end;
    if OldUninstaller <> '' then begin
      Result := UninstallOld;
      if Result <> '' then exit;
    end;
    for I := 0 to Copies.Count - 1 do OfferToDelete(Copies[I]);
    if Removed <> '' then begin
      Step('The older version is gone. Your photos, videos and projects were kept.', '', 4);
      if not WizardSilent then Sleep(900);
    end;
  finally
    Page.Hide;
  end;
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if (CurPageID = wpFinished) and (Removed <> '') then
    WizardForm.FinishedLabel.Caption := '{#AppTitle} {#AppVersion} is installed.' + #13#10#13#10 + Removed +
      'Your photos, videos and projects were kept.';
end;

function InitializeUninstall: Boolean;
begin
  Result := True;
  if IsRunning then begin
    Result := SuppressibleMsgBox('{#AppTitle} is open. Save your work in it first, then click OK to close it and continue.',
      mbInformation, MB_OKCANCEL, IDOK) = IDOK;
    if Result then CloseApp;
  end;
end;
