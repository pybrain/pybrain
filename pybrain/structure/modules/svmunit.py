__author__ = "Martin Felder and Marcus Grum"

import pickle


def _requireSklearn():
    """Import scikit-learn, or explain what is missing.

    This unit used to wrap the LIBSVM Python bindings directly. Those bindings
    exposed svm_model, svm_parameter and svm_problem as module-level names;
    current LIBSVM moved the parameters into an option string, so the old
    wrapper no longer fits. scikit-learn provides the same algorithms -- it
    builds on LIBSVM itself -- behind an interface that is maintained.
    """
    try:
        import sklearn.svm
    except ImportError:
        raise ImportError(
            "SVMUnit needs scikit-learn installed (pip install scikit-learn). "
            "It replaces the LIBSVM Python bindings this used to wrap, which "
            "are no longer distributed in the form the old code expected.")
    return sklearn.svm


class SVMUnit(object):
    """ This unit represents a Support Vector Machine, backed by scikit-learn.
    It functions somewhat like a Model or a Network, but combining it with
    other PyBrain Models is currently discouraged. Its main function is to
    compare against feed-forward network classifications. You cannot get or set
    model parameters, but you can load and save the entire model. Sequential
    data and backward passes are not supported. """

    def __init__(self, indim=0, outdim=0, model=None):
        """ Initializes as empty module.

        If `model` is given, initialize using this fitted scikit-learn
        estimator instead. `indim` and `outdim` are for compatibility only,
        and ignored."""
        self.reset()
        # set some dummy input/ouput dimensions - these become obsolete when
        # the SVM is initialized
        self.indim = 0
        self.outdim = 0
        self.setModel(model)

    def reset(self):
        """ Reset input and output buffers """
        self.input = None
        self.output = None

    def setModel(self, model):
        """ Set the SVM model. """
        self.model = model

    def loadModel(self, filename):
        """ Read the SVM model description from a file.

        Pickle rather than the LIBSVM text format the previous implementation
        used: a scikit-learn estimator carries state that format cannot hold.
        Old .model files are therefore not readable here.
        """
        with open(filename, 'rb') as handle:
            self.model = pickle.load(handle)

    def saveModel(self, filename):
        """ Save the SVM model description to a file """
        if self.model is None:
            raise ValueError("no model to save; train the unit first")
        with open(filename, 'wb') as handle:
            pickle.dump(self.model, handle)

    def forwardPass(self, values=False):
        """ Produce the output from the current input vector, or process a
        dataset.

        If `values` is False or 'class', output is set to the number of the
        predicted class. If True or 'raw', produces decision values instead.
        If 'prob', class probabilities are produced -- which requires the SVM
        to have been trained with ``probability=True``."""
        sample = [self.input]
        if values == "class" or values is False:
            self.output = self.model.predict(sample)[0]
        elif values == 'raw' or values is True:
            self.output = self.model.decision_function(sample)[0]
        else:  # values == "prob"
            # asking the estimator rather than for SVC's `probability` flag:
            # scikit-learn 1.9 deprecated that flag in favour of wrapping the
            # SVC in a CalibratedClassifierCV, which has no such attribute
            if not hasattr(self.model, 'predict_proba'):
                raise ValueError(
                    "this model cannot produce class probabilities; train the "
                    "SVM with probability=True, or wrap it in a "
                    "CalibratedClassifierCV")
            self.output = self.model.predict_proba(sample)[0]

    def activateOnDataset(self, dataset, values=False):
        """ Run the module's forward pass on the given dataset unconditionally
        and return the output as a list.

        :arg dataset: A non-sequential supervised data set.
        :key values: Passed trough to forwardPass() method."""
        out = []
        inp = dataset['input']
        for i in range(inp.shape[0]):
            self.input = inp[i, :]
            # carry out forward pass to get decision values for each class combo
            self.forwardPass(values=values)
            out.append(self.output)
        return out

    def getNbClasses(self):
        """ return number of classes the current model uses """
        return len(self.model.classes_)
