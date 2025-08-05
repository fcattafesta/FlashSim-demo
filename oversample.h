#include "ROOT/RDataFrame.hxx"
#include "TBranch.h"
#include "TFile.h"
#include "TTree.h"
#include <iostream>

TTree *oversample(TTree *tree_orig, TFile *outFile, int factor, int start = 0,
                  int stop = -1) {
  ULong64_t event = 0;
  ULong64_t progressive = start * factor;
  int fold = 0;
  outFile->cd();
  TTree *tree = new TTree("Events", "Events");
  tree->Branch("event", &event, "event/l");
  tree->Branch("fold", &fold, "fold/I");
  tree->Branch("progressive", &progressive, "progressive/l");
  tree_orig->SetBranchAddress("event", &event);
  // read only the event branch
  tree_orig->SetBranchStatus("*", 0);
  tree_orig->SetBranchStatus("event", 1);
  int imax = (stop >= 0) ? stop : tree_orig->GetEntries();
  if (imax > tree_orig->GetEntries())
    imax = tree_orig->GetEntries();
  for (int i = start; i < imax; i++) {
    if (i % 100000 == 0)
      std::cout << " oversampling inputs" << i << " " << progressive
                << std::endl;

    tree_orig->GetEntry(i);
    for (fold = 0; fold < factor; fold++) {
      tree->Fill();
      progressive++;
    }
  }
  tree_orig->SetBranchStatus("*", 1);
  tree_orig->BuildIndex("event");
  tree->AddFriend(tree_orig, "orig");

  tree->GetEntry(0);
  tree->SetBranchAddress("event", nullptr);
  tree->SetBranchAddress("fold", nullptr);
  tree->SetBranchAddress("progressive", nullptr);

  return tree;
}
