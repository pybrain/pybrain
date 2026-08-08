"""Supervised training of an :class:`SVMUnit`, backed by scikit-learn.

The previous implementation drove the LIBSVM Python bindings directly and
carried its own grid search over the cost and width parameters, complete with
a design-of-experiments variant and a plotting routine. scikit-learn's
``GridSearchCV`` does that job -- with cross-validation, parallelism and
refitting on the best parameters -- so the search classes here delegate to it
and keep only their PyBrain-facing names.
"""
__author__ = "Martin Felder and Marcus Grum"

import logging
import pickle


def _requireSklearn():
    try:
        import sklearn.svm                       # noqa: F401
        import sklearn.model_selection           # noqa: F401
    except ImportError:
        raise ImportError(
            "SVMTrainer needs scikit-learn installed (pip install "
            "scikit-learn). It replaces the LIBSVM Python bindings this used "
            "to wrap, which are no longer distributed in the form the old "
            "code expected.")
    import sklearn.svm
    import sklearn.model_selection
    return sklearn.svm, sklearn.model_selection


class SVMTrainer(object):
    """A class performing supervised learning of a DataSet by an SVM unit.
    See the remarks on :class:`SVMUnit`."""

    def __init__(self, svmunit, dataset, modelfile=None, plot=False):
        """ Initialize data and unit to be trained, and load the model, if
        provided.

        The passed `svmunit` has to be an object of class :class:`SVMUnit`
        that is going to be trained on the :class:`ClassificationDataSet`
        object dataset. Compared to FNN training we do not use a test data set;
        cross-validation is performed instead when a search is requested.

        If `modelfile` is provided, this model is loaded instead of training.
        `plot` is accepted for compatibility and ignored -- the previous
        implementation drew the grid it searched."""
        self.svm = svmunit
        self.ds = dataset
        self.svmtarget = dataset['target'].flatten()
        self.plot = plot
        self.searchlog = 'gridsearch_results.txt'
        # default parameters for training
        self.params = {'kernel': 'rbf'}

        if modelfile is not None:
            self.load(modelfile)

    def setParams(self, **kwargs):
        """ Set parameters for SVM training.

        Accepts scikit-learn's names, and translates the ones the LIBSVM
        wrapper used: `kernel_type` is `kernel`, and `log2C` / `log2g` are the
        base-2 logarithms of `C` and `gamma`, as the old grid search expressed
        them."""
        if 'kernel_type' in kwargs:
            kernel = kwargs.pop('kernel_type')
            self.params['kernel'] = (kernel.lower() if isinstance(kernel, str)
                                     else 'rbf')
        if 'log2C' in kwargs:
            self.params['C'] = 2 ** kwargs.pop('log2C')
        if 'log2g' in kwargs:
            self.params['gamma'] = 2 ** kwargs.pop('log2g')
        if 'searchlog' in kwargs:
            self.searchlog = kwargs.pop('searchlog')
        self.params.update(kwargs)

    def train(self, search=False, **kwargs):
        """ Train the SVM on the dataset.

        :key search: if true, search the cost and width parameters by
            cross-validation instead of using the ones set. Accepts the names
            'GridSearch' and 'GridSearchDOE' the previous implementation used;
            both now run the same cross-validated search.
        :key log2g: base 2 log of the RBF width parameter
        :key log2C: base 2 log of the slack parameter
        :key others: passed through to scikit-learn's SVC
        """
        svm, selection = _requireSklearn()
        self.setParams(**kwargs)

        inputs = self.ds['input']
        targets = self.ds['target'].flatten()

        if search:
            grid = {'C': [2.0 ** e for e in range(-5, 16, 2)],
                    'gamma': [2.0 ** e for e in range(-15, 4, 2)]}
            base = dict(self.params)
            base.pop('C', None)
            base.pop('gamma', None)
            searcher = selection.GridSearchCV(
                svm.SVC(**base), grid,
                cv=min(5, len(set(targets))) or 2)
            searcher.fit(inputs, targets)
            model = searcher.best_estimator_
            logging.info("Grid search selected: %r", searcher.best_params_)
            self._writeSearchLog(searcher)
        else:
            model = svm.SVC(**self.params)
            model.fit(inputs, targets)
            logging.info("Training completed with parameters: %r", self.params)

        self.svm.setModel(model)

    def _writeSearchLog(self, searcher):
        """Record what the search tried, as the old implementation did."""
        try:
            with open(self.searchlog, 'w') as handle:
                results = searcher.cv_results_
                for params, score in zip(results['params'],
                                         results['mean_test_score']):
                    handle.write("%r\t%.6f\n" % (params, score))
        except OSError as error:
            logging.warning("could not write %s: %s", self.searchlog, error)

    def save(self, filename):
        """ save the trained SVM """
        self.svm.saveModel(filename)

    def load(self, filename):
        """ load a trained SVM """
        self.svm.loadModel(filename)


class GridSearch(SVMTrainer):
    """Kept for compatibility: a trainer that always searches.

    The previous class implemented its own grid over cost and width and drew
    the result. It now runs :meth:`SVMTrainer.train` with a cross-validated
    search, which supersedes both.
    """

    def search(self, **kwargs):
        self.train(search=True, **kwargs)


class GridSearchDOE(GridSearch):
    """Kept for compatibility; identical to :class:`GridSearch`.

    The design-of-experiments variant sampled the grid more sparsely to save
    evaluations. GridSearchCV parallelises instead, which removes the reason
    for it.
    """
